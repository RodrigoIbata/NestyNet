# Fitting Examples

Demonstrations of NestyNet's function-fitting capabilities, from basic
one-model fits through compositional architectures, advanced training
strategies, and specialised applications.

## Suggested reading order

Start with `fit_simple.py`, then `fit_autograd.py` to see the analytic-vs-autograd
contrast. Move on to the composition examples (`fit_dual.py`, `fit_sequential.py`),
then explore whichever advanced topics interest you.

---

## Quick reference

| Script | Category | What it demonstrates |
|---|---|---|
| `fit_simple.py` | Basic | Core workflow: G_Model + LM optimizer on CSV data. The canonical starting point for every new user. |
| `fit_simple_cached_parallel.py` | Basic | Cached local-parallel direct-solve variant of `fit_simple.py`, with a timing sweep and runtime-vs-dataset-size plot. |
| `fit_autograd.py` | Basic | How to use the LM optimizer with any `torch.nn.Module` via `AutogradAdaptor`, when analytic derivatives are unavailable. |
| `fit_density_1d.py` | Basic | 1D probability density estimation: generate a mixture of Gaussians, bin into a histogram, and fit with `P_Model`. |
| `fit_image.py` | Basic | 2D image fitting with `P_Model`: generates a synthetic star field (FITS), fits 100 Gaussian components, and visualises residuals. Requires `astropy`. |
| `fit_dual.py` | Composition | Two models in series via `DualSegmentedAdaptor`, showing how an intermediate representation increases expressivity. |
| `fit_dual_concat.py` | Composition | DualSeg variant with a skip connection (`ConcatAdaptor`): model2 receives [h, x] instead of just h. |
| `fit_dual_multioutput.py` | Composition | `DualSegmentedAdaptor` applied to a multi-output problem (y0, y1), demonstrating vector-valued fitting. |
| `fit_sequential.py` | Composition | Three-stage deep composition via `SequentialAdaptor`, showing how to chain more than two models. |
| `fit_shared_local_multi_dataset.py` | Composition | Joint LM across multiple datasets with one shared base model and per-dataset local heads, demonstrating shared-vs-local parameter fitting with multiple residual factories. |
| `fit_canonical_init.py` | Progressive | Greedy boosting-style training: adds segments one at a time, initializing each from the current residual. Compares against random all-at-once to show when progressive init helps. |
| `fit_canonical_dual.py` | Progressive | Same progressive strategy applied to DualSeg models, demonstrating that staged segment addition works with compositional architectures. |
| `fit_staged_complexity.py` | Progressive | Multi-resolution workflow: train coarse segments, freeze them, add finer ones for detail, then polish amplitudes. Shows `freeze_segments` and `freeze_types` in a three-stage pipeline. |
| `fit_masked_segments.py` | Progressive | `MaskedProviderAdaptor` to freeze specific segments during training. Verifies that frozen parameters remain exactly unchanged. |
| `fit_transfer_learning.py` | Progressive | Transfer learning: train on a source function, freeze K (basis functions), then adapt only a/b/c to a new target with scarce data. Compares against training from scratch. |
| `fit_varpro.py` | VarPro | `VarProAdaptor` for separable problems: fits a double-exponential decay where linear amplitudes are solved analytically and only nonlinear rates are optimized. |
| `fit_complex.py` | Complex | Complex-valued fitting with `Complex_G_Model`, showing how to handle `_re`/`_im` column pairs and complex data types. |
| `fit_complex_dual.py` | Complex | Complex-valued DualSeg (experimental). Documents that this combination is challenging and may not converge. |
| `fit_constrained.py` | Constraints | Box-constrained LM on a radioactive decay model: enforces non-negativity on physical parameters (amplitudes, background) and verifies constraints hold. |
| `fit_multiplicative_gauge.py` | Advanced | L-BFGS escape hatch demo: fits `y = sin(x1)*cos(x2)` with `f = NN1(x)*NN2(x)`, whose multiplicative gauge freedom stalls LM. Compares with and without the escape. |
| `fit_ras_clustering.py` | Advanced | Regularized Adaptive Segmentation: groups segments into clusters and optimises cluster-by-cluster for better scaling on large models. |
| `fit_outer_function.py` | Advanced | Automatic output-transformation search: tries sqrt, log, exp, and 20+ other transformations, selects the best by validation loss, then runs full DualSeg training. |
| `fit_benchmark_functions.py` | Validation | Tests the optimizer on Rosenbrock (narrow valley) and Himmelblau (multi-modal) standard benchmarks, with stratified sampling and publication-quality visualisations. |
| `fit_uncertainties.py` | Validation | Parameter covariance estimation via `estimate_parameter_uncertainty()`, comparing LM-derived uncertainties against the analytic solution for linear regression. |
| `fit_galactic_potential.py` | Application | Fits the Miyamoto-Nagai galactic disk potential from synthetic data, demonstrating a real astrophysical application. |
| `LM_Adam_LBFGS_compared.py` | Comparison | Side-by-side timing and convergence comparison of LM vs Adam vs L-BFGS on the same fitting problem. |
| `compare_normalized_tilt_vs_p_model.py` | Comparison | Head-to-head density fit of `NormalizedTiltAdaptor(G_Model)` versus `P_Model` on a curved 2D target, with PDF/JSON outputs and box-mass diagnostics. |
| `benchmark_segmented_vs_autograd.py` | Comparison | Visual LM runtime benchmark of `SegmentedAdaptor` vs `AutogradAdaptor` across multiple segment counts and block sizes, with speedup bars and CSV export. |
| `compare_jax.py` | Comparison | Pure-JAX reimplementation of G_Model + LM for cross-framework speed benchmarking. Requires `jax`. |

---

## By category

### Basic fitting

| Script | Description |
|---|---|
| `fit_simple.py` | **Start here.** Loads CSV data, builds a `G_Model`, wraps it in `SegmentedAdaptor`, and trains with the Predictive LM optimizer. Demonstrates batching, quadratic extrapolation, and the standard train/validate loop. |
| `fit_simple_cached_parallel.py` | Cached local-parallel direct-solve version of `fit_simple.py`. Reuses prepared full-dataset batches across LM steps and benchmarks runtime versus dataset size, writing a CSV plus timing plot. |
| `fit_autograd.py` | Same workflow but with a plain `torch.nn.Module` MLP and `AutogradAdaptor`, showing how to use the LM optimizer without analytic derivatives. |
| `fit_density_1d.py` | Fits a synthetic mixture of Gaussians using `P_Model` for 1D probability density estimation. Self-contained with data generation, histogram binning, and plotting. |
| `fit_image.py` | Fits a 2D astronomical image (FITS format) using `P_Model` with 100 segments and parameter batching. Self-contained: generates a synthetic star field, fits it, and shows residuals. Requires `astropy`. |

### Model composition

| Script | Description |
|---|---|
| `fit_dual.py` | Two models in series via `DualSegmentedAdaptor`: x -> model1 -> h -> model2 -> y. The intermediate representation lets the first model learn features that the second model combines. |
| `fit_dual_concat.py` | Variant with a skip connection via `ConcatAdaptor` -- model2 receives [h, x], preserving access to the original inputs alongside learned features. |
| `fit_dual_multioutput.py` | `DualSegmentedAdaptor` for vector-valued targets (y0, y1), showing that composition works with multiple output dimensions. |
| `fit_sequential.py` | Three-stage deep composition via `SequentialAdaptor`, demonstrating chains longer than two. |
| `fit_shared_local_multi_dataset.py` | Multi-dataset joint fit with shared and local parameters: one shared nonlinear component plus independent per-dataset local heads, optimized in a single LM solve using multiple residual-module factories. |

### Progressive and transfer training

| Script | Description |
|---|---|
| `fit_canonical_init.py` | Adds segments one-by-one using `canonical_init_segment_from_residual` (greedy boosting). Compares against random all-at-once and shows that canonical can match the same quality with fewer segments. Self-contained with synthetic data. |
| `fit_canonical_dual.py` | Progressive segment addition applied to DualSeg models. Shows that staged training works with compositional architectures and includes a reproducibility check. |
| `fit_staged_complexity.py` | Three-stage multi-resolution pipeline: (1) train coarse segments, (2) freeze them and add fine segments, (3) freeze K and polish amplitudes. Uses `freeze_segments` and `freeze_types`. Self-contained. |
| `fit_masked_segments.py` | `MaskedProviderAdaptor` to freeze segments 0-9 while training 10-19. Explicitly verifies that frozen parameters have zero drift. |
| `fit_transfer_learning.py` | Transfer a trained basis (frozen K) to a new target function, re-fitting only amplitudes and biases. Compares against from-scratch training and honestly reports when transfer hurts. Self-contained. |

### Variable Projection

| Script | Description |
|---|---|
| `fit_varpro.py` | `VarProAdaptor` on a double-exponential decay y = A1 e^{-p1 t} + A2 e^{-p2 t}. Linear parameters (A) are solved analytically; only nonlinear rates (p) are optimized. Self-contained. |

### Complex-valued fitting

| Script | Description |
|---|---|
| `fit_complex.py` | Complex-valued function fitting with `Complex_G_Model`, handling `_re`/`_im` column pairs. |
| `fit_complex_dual.py` | Two chained complex models via DualSeg (experimental). |

### Constraints

| Script | Description |
|---|---|
| `fit_constrained.py` | Box-constrained LM on a radioactive decay model with non-negativity constraints on amplitudes and background. Self-contained; verifies that constraints hold and parameters match ground truth. |

### Advanced features

| Script | Description |
|---|---|
| `fit_ras_clustering.py` | Regularized Adaptive Segmentation -- groups segments into clusters for more efficient optimization of large models. Has a synthetic-data mode so no external files are needed. |
| `fit_outer_function.py` | Tries 20+ non-differentiable output transformations (sqrt, log, exp, ...), selects the best by validation loss, then does a full DualSeg training pass. Note: slow to run due to the search over transformations. |
| `fit_multiplicative_gauge.py` | Demonstrates the **L-BFGS escape hatch** on a problem with multiplicative gauge degeneracy. Fits `y = sin(x1)*cos(x2)` using `f(x) = NN1(x) * NN2(x)` (two G_Models multiplied via `AutogradAdaptor`). The gauge freedom `NN1 -> alpha*NN1, NN2 -> NN2/alpha` makes J^T J rank-deficient, causing LM to stall with rising lambda. The L-BFGS escape detects consecutive step rejections, runs a short burst of L-BFGS with Armijo line search, then returns control to LM with a reset lambda. The script compares training with and without the escape, showing ~250x loss improvement on the default seed. Self-contained. |

### Validation and benchmarks

| Script | Description |
|---|---|
| `fit_benchmark_functions.py` | Tests the optimizer on Rosenbrock (narrow valley) and Himmelblau (multi-modal) functions. Self-contained with stratified sampling and publication-quality visualisations. |
| `fit_uncertainties.py` | Estimates parameter covariance and uncertainties from a simple linear regression, comparing against the analytic solution. |
| `compare_normalized_tilt_vs_p_model.py` | Compares a hard-normalized tilted `G_Model` against `P_Model` on a smooth 2D crescent density over a finite box. Saves a figure plus JSON summary, and reports box-mass capture for both arms. |

### Domain-specific applications

| Script | Description |
|---|---|
| `fit_galactic_potential.py` | Fits the Miyamoto-Nagai galactic disk potential phi(R,z) = -GM / sqrt(R^2 + (a + sqrt(z^2 + b^2))^2). Self-contained with synthetic data. |

### Cross-framework comparisons

| Script | Description |
|---|---|
| `LM_Adam_LBFGS_compared.py` | LM vs Adam vs L-BFGS on the same fitting problem with timing and convergence comparison. |
| `benchmark_segmented_vs_autograd.py` | Sweeps segment counts and segmented block sizes, then plots LM step time and speedup vs autograd. Self-contained synthetic data benchmark. |
| `compare_jax.py` | A pure-JAX reimplementation of the G_Model + LM workflow for speed comparison. Requires `jax`. |

Quick run:
```bash
python examples/fitting/benchmark_segmented_vs_autograd.py \
  --num-segments 20 30 40 60 \
  --seg-block-sizes 8 16 \
  --output examples/fitting/segmented_vs_autograd_speedup.png
```
