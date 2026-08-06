# Plummer examples

This directory keeps the current Plummer DF factorization experiments plus a
small shared utility module.  The older monolithic 6D, spherical-DF, and compact
analytic factorized prototypes were removed from this directory to keep the
example set focused.

## Shared utilities

`plummer_utils.py` contains the common Plummer ingredients used by both runnable
examples: exact DF values, fair 6D sampling, random directions, projected
Plummer reference densities, projection grids, and LOS-dispersion diagnostics.

## Conditional velocity at true radius

```bash
python examples/Plummer/fit_plummer_conditional_velocity.py
```

This is the control experiment with the spatial density fixed to the exact
Plummer density.  It samples full 6D Plummer phase-space points, uses the true
3D radius of each sample, rescales velocities as `u = v / v_esc(r)`, and fits a
normalized 3D `T_Model` or `P_Model` to `q0(u)` by NestyNet LM likelihood.  The
implied conditional density is `q(v | r) = v_esc(r)^-3 q0(v / v_esc(r))`.

The CBE term uses the analytic `q0` and `grad_u q0` parameter derivatives from
the underlying `P_Model`/`T_Model`; it does not use Torch autograd for the
physics residual.

```bash
python examples/Plummer/fit_plummer_conditional_velocity.py \
  --velocity-model t-model --segments 16 --cbe-weight 1.0
```

For a quick smoke run:

```bash
python examples/Plummer/fit_plummer_conditional_velocity.py \
  --velocity-model t-model --segments 4 --train 300 --val 300 \
  --epochs 2 --u-grid 12 --no-plot
```

## Joint density and conditional velocity

```bash
python examples/Plummer/fit_plummer_joint_density_velocity.py
```

This is the main current experiment.  It fits
`f(x,v) = rho_alpha(x) v_esc(x)^-3 q_beta(v / v_esc(x))`, where `rho_alpha` is
a normalized `Spherical_Density_Model` that accepts Cartesian `(x,y,z)` while
remaining rotationally invariant by construction, and `q_beta` is a normalized
3D velocity `T_Model`/`P_Model`.  The Plummer potential and escape-speed scale
are still fixed in this experiment.

The output figure has two rows of diagnostics: `(R, v_los)` true/model/residual
on top, and projected spatial density in `(x,y)` on the bottom.  The spatial
density row uses the default window `x,y in [-3,3]` and shows analytic Plummer
surface density, projected model density, and validation data minus model.

The optional CBE term uses analytic density, velocity, and parameter
derivatives from the two submodels:

```bash
python examples/Plummer/fit_plummer_joint_density_velocity.py \
  --density-kernel student-t --density-segments 4 \
  --velocity-model t-model --segments 16 --cbe-weight 1.0
```

For an exact-density sanity initialization:

```bash
python examples/Plummer/fit_plummer_joint_density_velocity.py \
  --density-kernel student-t --density-segments 1 \
  --density-exact-plummer-init --velocity-model t-model --segments 16
```

For a quick smoke run:

```bash
python examples/Plummer/fit_plummer_joint_density_velocity.py \
  --density-segments 2 --segments 3 --train 300 --val 300 \
  --epochs 2 --rproj-bins 16 --vlos-bins 18 --z-quadrature 48 \
  --xy-bins 24 --density-z-quadrature 48 --no-plot
```
