# Hamiltonian Examples

These examples demonstrate learning canonical transformations and
action-angle variables from data using NestyNet's analytic derivatives and
implicit differentiation framework.

## Scripts

### `ActionAngles.py`

Learns action-angle coordinates for a 3-D galactic potential from FITS orbit
data.  A type-2 generating function `G(theta_d, J)` is represented by a
`tJ_Model` segmented network.  At each forward pass the true actions `J` are
found by root-solving the implicit relation

    J_d = J + dG/d(theta_d)

using a W4 (Okawa) iteration that exploits the model's analytic gradient and
Hessian.  Training minimises `||J_pred - J_true||^2` with the
Levenberg-Marquardt optimiser and stops when the validation chi-squared
increases.

Requires `nestynet_extras` (for `astro_utils`, `orbit_utils`, `root_utils`)
and the orbit file `data/generate_orbits0.fits`.

```bash
python ActionAngles.py
```

### `Pendulum_HJ_from_data.py`

Supervised learning of the pendulum's action from simulated phase-space
trajectories.  The dimensionless pendulum Hamiltonian is

    H(q, p) = p^2/2 + (1 - cos q)

A harmonic oscillator serves as the "toy" integrable system whose
action-angle variables `(theta', J')` are known analytically.  A `G_Model`
generating function is trained via `PendulumActionsImplicitProvider` to
recover the true pendulum action `J(E)` (computed by quadrature) from the toy
coordinates.  After training, action constancy along orbits is verified.

Optionally produces a three-panel plot (predicted vs true action, error vs
energy, training loss) saved as `pendulum_hj_training.png`.

```bash
python Pendulum_HJ_from_data.py
```

### `SHO_Complex_GeneratingFunction.py`

Learns the exact type-2 generating function `S(q, J)` of the simple harmonic
oscillator using a `Complex_G_Model` (complex-valued segmented network).  The
key insight is that `S` has branch points at the classical turning points
`q = +/- sqrt(2J/omega)`, so a complex network can learn the function on real
data and automatically provide the correct analytic continuation into the
classically forbidden region.

Training uses either the LM optimiser (default, faster) or Adam.  After
training the script verifies gradient accuracy (`dS/dq = p`) and tests the
analytic continuation beyond the turning points.

Optionally saves a four-panel diagnostic plot as
`sho_complex_generating_function.png`.

```bash
python SHO_Complex_GeneratingFunction.py
```

## Data

The `data/` subdirectory contains `generate_orbits0.fits`, a pre-computed set
of stellar orbits in a galactic potential used by `ActionAngles.py`.
