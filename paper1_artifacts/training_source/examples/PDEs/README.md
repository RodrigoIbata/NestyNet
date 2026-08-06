# PDE Examples

This directory contains curated, user-facing PDE examples for NestyNet.

## Goals

- Show physically meaningful PDE problems with working end-to-end scripts.
- Keep each canonical example tied to a concrete physics context (for example: electrostatics, gravity, and phase transitions).
- Keep examples readable and reproducible.
- Avoid duplicate/unfinished variants that confuse users.

## Canonical Examples (Verified)

### `examples/PDEs/Poisson_PDE.py`
- 1D Poisson equation baseline.
- Good first PDE example.

### `examples/PDEs/Poisson_PDE_DualSeg.py`
- 1D Poisson with dual segmented architecture.
- Useful for understanding composite segmented providers.

### `examples/PDEs/Poisson_2D_Gravity.py`
- 2D Poisson gravity with Gaussian-smoothed point masses and visual diagnostics.
- Includes a clean runtime cache setup for headless plotting.

### `examples/PDEs/FokkerPlanck_forecasting.py`
- 1D Fokker-Planck time-series forecasting example.
- Simulates a 1D Ornstein-Uhlenbeck process, builds histogram snapshots P(x, t).
- Trains `P_Time_Model` (Nx=1) with data + 1D FP PDE constraints.
- Evaluates held-out future snapshots and reports forecast errors.

### `examples/PDEs/FokkerPlanck_forecasting_conditional.py`
- **Conditional density forecasting** with a 2D `P_Time_Model` (data-only, no PDE).
- Simulates two correlated OU processes (X, Q) with high correlation (ρ=0.9).
- Learns the joint density P(x, Q | t) from 2D histogram snapshots.
- At held-out times, derives the **marginal** P(x | t) by integrating over Q, and the
  **conditional** P(x | t, Q_obs) by slicing the joint at an observed Q value.
- Demonstrates that conditioning on Q narrows the predicted density for x
  (70–80% variance reduction), producing sharper forecasts than the marginal alone.
- Compares both against closed-form bivariate Gaussian solutions.
- Uses `ResidualsModule(weight=...)` for data emphasis instead of row repetition.
- Produces three diagnostic figures: joint heatmaps, marginal-vs-conditional
  density snapshots, and trajectory/scatter plots.

### `examples/PDEs/FokkerPlanck_forecasting_2Dconditional.py`
- Same conditional density forecasting problem as above, but adds **2D Fokker-Planck
  PDE constraints** via `FokkerPlanck2D_SegmentedAdaptor` during training.
- Trains with two residual factories: data histograms + FP2D PDE/BC residuals.
- PDE regularization improves temporal smoothness of the learned joint density.
- 16 Gaussian components (480 parameters), 128 collocation points; runs on CPU in
  a few minutes.
- Reports the same variance-reduction and L2-improvement metrics as the data-only
  version (typically 70–80% variance reduction, 60–80% L2 improvement).

### `examples/PDEs/Burgers1D_periodic_IC.py`
- 1D viscous Burgers equation with periodic boundary condition and sine IC.
- Uses a two-stage run: IC warmup fit, then PDE + BC + IC refinement.
- Saves solution snapshots and residual diagnostics.

### `examples/PDEs/Euler_Lagrange_simple.py`
- Electrostatics from a variational principle (Euler-Lagrange).
- Solves Laplace's equation as minimization of field energy in a square cavity.
- Compares learned potential and electric field to an analytic solution.

### `examples/PDEs/Euler_Lagrange_AllenCahn.py`
- Nonlinear Allen-Cahn phase-field interface from an Euler-Lagrange energy.
- Connects directly to phase transitions: `u` is an order parameter and the
  double-well potential encodes two stable phases near `u≈-1` and `u≈+1`.
- Solves `eps^2 * Delta u - (u^3 - u) = 0` in 2D with Dirichlet BC from an analytic tanh profile.
- Reports field/gradient errors and PDE residual diagnostics; saves interface and energy-density plots.

## Other Files In This Directory

### `examples/PDEs/IC_HelloWorld.py`
- Experimental/diagnostic PDE script.
- Kept for internal development reference, not part of the curated user-facing set.

### Generated `*.png` files
- These are output artifacts from running the examples.
- They are useful for quick visual checks but are not source examples.

## Fokker-Planck Note

The maintained paths are:
- `FokkerPlanck_forecasting.py` — 1D marginal forecasting with PDE constraints.
- `FokkerPlanck_forecasting_conditional.py` — 2D joint/conditional forecasting (data-only).
- `FokkerPlanck_forecasting_2Dconditional.py` — 2D joint/conditional forecasting with FP2D PDE constraints.

## Running

Examples:

```bash
python examples/PDEs/Poisson_PDE.py
python examples/PDEs/Poisson_PDE_DualSeg.py
python examples/PDEs/Poisson_2D_Gravity.py
python examples/PDEs/FokkerPlanck_forecasting.py
python examples/PDEs/FokkerPlanck_forecasting_conditional.py
python examples/PDEs/FokkerPlanck_forecasting_2Dconditional.py
python examples/PDEs/Burgers1D_periodic_IC.py
python examples/PDEs/Euler_Lagrange_simple.py
python examples/PDEs/Euler_Lagrange_AllenCahn.py
```

Useful knobs:

- `FP_FORECAST_EPOCHS`
- `FP_FORECAST_PATHS`
- `FP_FORECAST_COLL`
- `FP_FORECAST_DATA_WEIGHT`
- `FP_FORECAST_TRAIN_FRACS`
- `FP_FORECAST_HOLDOUT_FRACS`
- `FP_COND_EPOCHS`
- `FP_COND_PATHS`
- `FP_COND_RHO`
- `FP_COND_DATA_WEIGHT`
- `FP_COND_TRAIN_FRACS`
- `FP_COND_HOLDOUT_FRACS`
- `FP2D_EPOCHS`
- `FP2D_COLL`
- `FP2D_PDE_WEIGHT`
- `FP2D_BC_WEIGHT`
- `FP2D_IC_WEIGHT`
- `FP2D_DATA_WEIGHT`
- `FP2D_TRAIN_FRACS`
- `FP2D_HOLDOUT_FRACS`
- `BURGERS_EPOCHS`
- `BURGERS_WARMUP_EPOCHS`
- `BURGERS_COLL`
- `BURGERS_N_BC`
- `BURGERS_N_IC`
- `EL_EPOCHS`
- `EL_WARMUP_EPOCHS`
- `EL_COLL`
- `EL_BC_WEIGHT`
- `EL_PIN_COLL`
- `AC_EPOCHS`
- `AC_WARMUP_EPOCHS`
- `AC_COLL`
- `AC_BC_WEIGHT`
- `AC_EPS`
- `AC_PIN_COLL`

## Limitations

- These are demonstration scripts, not production solvers.
- Default settings trade runtime and accuracy for a practical example run on CPU.
- Forecast quality depends on snapshot coverage, model capacity, and PDE/data weighting.
- `Burgers1D_periodic_IC.py` uses a custom FD linearization path; it keeps
  `BURGERS_SKIP_JAC_SANITY=1` by default to bypass the generic FD/JVP audit.
