# ODE Examples: Aims and Limitations

This directory contains a mix of reference and exploratory ODE demos.

The files explicitly verified so far in this branch are:

- `SHO_lagrangian.py`
- `lagrangian_projected_trace_benchmark.py`
- `SHO_leapfrog.py`
- `grav_pot.py`
- `plummer_el_action.py`
- `plummer_el_lagrangian_fit.py`
- `plummer_el_lagrangian_fit_curriculum.py`
- `export_plummer_action_dataset.py`

## What "verified" means here

- The script runs end-to-end in the current codebase.
- Training converges to low error on its synthetic task.
- For `SHO_leapfrog.py`, multi-step chains run without Jacobian sanity failures.
- For `grav_pot.py`, force recovery and long-rollout energy drift are reported.

This is a practical implementation check, not a claim of universal physical discovery.

## Plummer EL/Action workflow (for constrained fitting + SR)

If your goal is to showcase constrained learning and integration in a realistic orbital system, the Plummer scripts are intended to be used together:

1. `plummer_el_action.py`:
   - pure mechanics check on true dynamics
   - verifies `S = int L dt ~= int p.dq - int H dt` and `int p.dq ~= int p_r dr + int p_phi dphi`
2. `plummer_el_lagrangian_fit.py`:
   - learns `V(r)` with Euler-Lagrange constrained stepping (fixed kinetic term)
   - evaluates short-horizon fit + long-rollout behavior
3. `plummer_el_lagrangian_fit_curriculum.py`:
   - same constrained model with staged horizon growth (`1 -> 2 -> 4 -> ...`)
   - includes phase acceptance/rollback and action diagnostics on learned rollouts
4. `export_plummer_action_dataset.py`:
   - exports cycle-level invariants, frequencies, and action components for symbolic regression
   - includes identity residual columns to filter/weight high-quality samples

This sequence gives a clean story: verify variational identities first, then fit under EL constraints, then export SR-ready targets with canonical action structure.

## `SHO_lagrangian.py` (recommended first example)

Aim:
- Demonstrate a canonical, interpretable Lagrangian architecture:
  - `L(q, v) = 0.5 * v^2 - V(q)`
- Learn only `V(q)` from data.
- Show both rollout quality and recovered potential quality, with a saved plot.

Useful for users because:
- It is robust and easy to reason about.
- It demonstrates `LagrangianStepAdaptor` with explicit physics structure.

Limitations:
- The form is intentionally constrained (separable with fixed unit mass).
- It is not a free-form "discover any Lagrangian" setup.
- Potential has an additive gauge freedom; using `G_Model_ZeroAtOrigin` anchors the origin but still imposes a modeling choice.

Typical run:

```bash
python examples/ODEs/SHO_lagrangian.py
```

## `lagrangian_projected_trace_benchmark.py` (exact projected-trace benchmark)

Aim:
- Benchmark the generic exact projected-trace path for `LagrangianStepAdaptor`
  and `DynamicsSequentialAdaptor`.
- Use a direct scalar `G_Model` + `SegmentedAdaptor` lagrangian so the script
  exercises the real optimized fast path, not a custom fallback wrapper.
- Compare warm-cache and cold end-to-end timings against an external autograd
  reference.

Useful for users because:
- It provides a concrete performance sanity check for the optimized dynamics
  trace stack.
- It reports both timing and numerical agreement.
- It makes it easy to see how cost scales with state dimension and rollout
  depth.

Limitations:
- This is a microbenchmark, not a scientific discovery example.
- CPU/GPU timing conclusions depend on hardware and PyTorch version.
- The stage-level fallback numbers are diagnostic only; they are not the
  recommended execution path.

Typical run:

```bash
python examples/ODEs/lagrangian_projected_trace_benchmark.py
```

Quick reduced run:

```bash
LPTB_DIMS=1,2 LPTB_STAGE_BATCH=64 LPTB_DYN_BATCH=8 LPTB_WARM_REPEATS=1 \
python examples/ODEs/lagrangian_projected_trace_benchmark.py
```

## `SHO_leapfrog.py` (minimal adaptor example)

Aim:
- Demonstrate `DynamicsSequentialAdaptor` with leapfrog stages and shared parameters across stages.
- Provide a compact example of potential learning through symplectic stepping.

Useful for users because:
- It is a minimal dynamics-conveyor example with clear stage structure.
- It is a good starting point for experimenting with multi-step training.

Limitations:
- Also assumes separable dynamics consistent with leapfrog-style integration.
- No built-in summary plot (prints metrics/samples to stdout).
- Behaves best with sensible `dt`, horizon, and model scale choices.

Typical run:

```bash
python examples/ODEs/SHO_leapfrog.py
```

## `Duffing_wrong_model.py` and `compare_duffing_wrong_model_exact_curvature.py`

Aim:
- Build an intentionally irreducible-residual Exact Curvature benchmark.
- Generate teacher data from a damped Duffing system,
  - `q'' + damping * q' + k * q + beta * q^3 = 0`
- Fit it with the existing conservative Lagrangian model
  - `L(q, v) = 0.5 * v^2 - V(q)`
- Report held-out long-rollout error, time-to-threshold, accepted-step fraction,
  and long-horizon energy mismatch.

Useful for users because:
- It probes Exact Curvature in the regime where Gauss-Newton is not expected to
  be exact near the solution.
- It uses amplitude-spanning initial-condition grids rather than a single
  easy rollout.
- The compare script writes JSON and CSV artifacts for paired baseline vs exact
  analysis.

Limitations:
- The current teacher mismatch is dissipative rather than time-forced.
- The benchmark still depends on the local-manifold subspace capturing the
  relevant bad directions.
- A weak result here can mean either "exact curvature is not needed" or
  "the reduced subspace projected the correction away"; inspect the exact-lane
  diagnostics before drawing conclusions.

Typical runs:

```bash
python examples/ODEs/Duffing_wrong_model.py
python examples/ODEs/compare_duffing_wrong_model_exact_curvature.py
```

## `grav_pot.py` (gravitational potential recovery)

Aim:
- Learn a central gravitational potential from orbital trajectory data.
- Use multi-step curriculum training with `DynamicsSequentialAdaptor`.
- Validate not just terminal state fit, but also force-field quality and energy drift.

Useful for users because:
- It includes stronger diagnostics than a one-step trajectory fit.
- It demonstrates a practical physics prior:
  - enforce central symmetry by learning a radial potential `V(r)` and lifting to 2D.
- Its default settings are tuned toward higher accuracy (force recovery), with a higher runtime cost.

Limitations:
- The radial-symmetry prior is deliberate; this is not unconstrained potential discovery.
- Quality still depends on data range (`r_min`, `r_max`) and training budget (`GRAV_PHASE_MAX_ITER`).
- The learned potential is only validated over the sampled radius range, not near `r -> 0`.

Typical run:

```bash
python examples/ODEs/grav_pot.py
```

Show even more of one trajectory in the saved orbit panel:

```bash
GRAV_PLOT_ORBITS=2.0 python examples/ODEs/grav_pot.py
```

Faster (lower-accuracy) run:

```bash
GRAV_PHASE_MAX_ITER=80 GRAV_NTRAIN=768 python examples/ODEs/grav_pot.py
```

## `plummer_el_action.py` (Euler-Lagrange and `\int p\,dq` in a Plummer sphere)

Aim:
- Demonstrate the direct link between Euler-Lagrange dynamics and the canonical action integral on a realistic central potential.
- Use the planar Plummer potential
  - `V(r) = -GM/sqrt(r^2 + b^2)`
- Verify numerically, on one bound orbit:
  - Euler-Lagrange residual: `qdd + grad(V) ~ 0`
  - Action identity: `S = int L dt ~ int p.dq - int H dt`
  - Coordinate decomposition: `int p.dq ~ int p_r dr + int p_phi dphi`
  - Stationarity of action under fixed-endpoint perturbations.

Useful for users because:
- It gives a concrete physics bridge from variational equations to canonical 1-forms.
- It is lightweight (no training loop) and runs quickly on CPU.
- It complements the learned-potential demos by validating mechanics identities directly.

Limitations:
- This is a numerical demonstration, not a learned-model discovery task.
- The radial action estimate is from one detected pericenter-to-pericenter cycle.
- Discrete quadrature/integration error remains finite and depends on `dt` and runtime.

Typical run:

```bash
python examples/ODEs/plummer_el_action.py
```

Tighter (longer) run:

```bash
PLUMMER_DT=2e-3 PLUMMER_STEPS=10000 python examples/ODEs/plummer_el_action.py
```

## `plummer_el_lagrangian_fit.py` (NestyNet EL-constrained fit in a Plummer sphere)

Aim:
- Learn a central potential with NestyNet while enforcing dynamics through a Lagrangian adaptor.
- Use the constrained form:
  - `L(q, v) = 0.5 * |v|^2 - V(r)` with learned `V(r)`.
- Fit multi-step trajectory prefixes from synthetic Plummer orbit data, then test long rollouts.
- Report both fit quality and action-form diagnostics.

Useful for users because:
- It showcases NestyNet as a constrained physics learner, not just a post-hoc verifier.
- It demonstrates `LagrangianStepAdaptor` in 2D orbital dynamics.
- It keeps the kinetic term exact and only learns the potential.

Limitations:
- Default training uses a short multi-step prefix (`PLF_TRAIN_STEPS`) for runtime/stability balance.
- Long-rollout quality still depends on data coverage (`r_min`, `r_max`) and training budget.
- It is a demonstration setup, not a production orbit-fitting pipeline.

Typical run:

```bash
python examples/ODEs/plummer_el_lagrangian_fit.py
```

Longer fit:

```bash
PLF_MAX_ITER=120 python examples/ODEs/plummer_el_lagrangian_fit.py
```

## `plummer_el_lagrangian_fit_curriculum.py` (staged EL-constrained Plummer fit)

Aim:
- Train the same constrained Plummer Lagrangian model with an explicit multi-phase horizon curriculum.
- Use `DynamicsStageSequentialAdaptor(..., loss_mode="prefix")` so each phase supervises prefixes up to that horizon.
- Keep Euler-Lagrange structure fixed while only learning `V(r)`.

Useful for users because:
- It is a direct showcase of NestyNet integration and staged optimization behavior.
- It includes per-phase acceptance/rejection with rollback, then evaluates both short-horizon and long-rollout quality.
- It reports action-form diagnostics on learned rollouts (`W_cart`, `W_r`, `W_phi`, `H_dt`, `S_td`).

Limitations:
- Runtime is higher than the non-curriculum script.
- Final quality still depends on horizon schedule and per-phase optimizer budget.
- This remains a controlled synthetic setup, not an observational orbit inference pipeline.

Typical run:

```bash
python examples/ODEs/plummer_el_lagrangian_fit_curriculum.py
```

Useful knobs (all `PLFC_*`):
- Curriculum shape:
  - `PLFC_STEPS` (final horizon), `PLFC_STEP_SCHEDULE` (e.g. `1,2,4,8`)
- Per-phase training:
  - `PLFC_PHASE_MAX_ITER`, `PLFC_PHASE_MIN_ITER`, `PLFC_PHASE_PATIENCE`, `PLFC_PHASE_ACCEPT_RATIO`
- Data and rollout:
  - `PLFC_NTRAIN`, `PLFC_NVAL`, `PLFC_EVAL_STEPS`, `PLFC_DT_MODEL`, `PLFC_DT_DATA`

Quick smoke command:

```bash
PLFC_STEPS=4 PLFC_PHASE_MAX_ITER=8 python examples/ODEs/plummer_el_lagrangian_fit_curriculum.py
```

## `export_plummer_action_dataset.py` (dataset builder for symbolic regression)

Aim:
- Export a supervised dataset from bound planar Plummer orbits for symbolic regression.
- Extract one radial cycle per accepted orbit (pericenter -> next pericenter).
- Save both SR targets and canonical action components for physics consistency checks.

Typical run:

```bash
python examples/ODEs/export_plummer_action_dataset.py \
  --output examples/ODEs/plummer_action_dataset.npz \
  --n-orbits 2000 --max-trials 30000
```

Example export directly to a sibling SR repo:

```bash
python examples/ODEs/export_plummer_action_dataset.py \
  --output /path/to/SR-project/data/plummer_action_dataset.npz \
  --n-orbits 4000 --max-trials 80000
```

Saved columns (`.npz`):

- Core invariants / geometry:
  - `energy`, `L`, `r_p`, `r_a`
- Main SR targets:
  - `J_r`, `T_r`, `DeltaPhi`, `Omega_r`, `Omega_phi`
- Action components:
  - `W_cart`   = `\int p·dq`
  - `W_r`      = `\int p_r dr`
  - `W_phi`    = `\int p_phi dphi`
  - `H_dt`     = `\int H dt`
  - `S_td`     = `\int L dt`
- Identity diagnostics:
  - `action_identity_error` = `|S_td - (W_cart - H_dt)|`
  - `coord_form_error`      = `|W_cart - (W_r + W_phi)|`
- Additional quality diagnostics:
  - `rel_energy_drift_cycle`, `rel_angmom_drift_cycle`
  - `el_res_rms_cycle`, `el_res_max_cycle`
  - `radial_contrast`, `cycle_i0`, `cycle_i1`
- Dimensionless SR-friendly fields:
  - `epsilon` = `E*b/(GM)`
  - `ell`     = `L/sqrt(GMb)`
  - `j_r`     = `J_r/sqrt(GMb)`
  - `tau_r`   = `T_r*sqrt(GM/b^3)`
- Metadata:
  - `GM`, `b`, `dt`, `steps`, `seed`, `n_trials`, `n_accepted`

## Other files in this folder

Files such as `SHO_curriculum.py`, `grav.py`, and `henon_heiles_curriculum.py` are currently exploratory examples. They may be useful, but they are not yet part of the "verified so far" subset documented above.
