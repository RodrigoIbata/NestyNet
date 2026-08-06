# Look Mummy, no y

Data-only discovery of laws from raw tables, with no column designated as
the target.  This directory prototypes the target-less mode: each discovery
routine receives *only* a table and its full per-row measurement
covariances, and is asked to model it.  The examples form a ladder; every
script is self-contained, deterministic, and prints its own certificates.

| Script | Rung | What it discovers |
|---|---|---|
| `look_mummy_no_y.py` | one exact law | Kepler III, `a^3/T^2 = 1`, from a 3-column planet table |
| `two_laws.py` | codimension 2 + the basis gauge | `a v^2 = 4 pi^2` and `T v^3 = (2 pi)^3`, constants snapped to named values |
| `soft_law.py` | intrinsic scatter | `T = a^(3/2)` as a population relation with measured cosmic scatter |
| `latent_chart.py` | extensible charts + latent charts | energy conservation via a squares chart; a damped spiral no chart holds, fitted as a NestyNet latent surface |

## Rung 1: one exact law (`look_mummy_no_y.py`)

48 rows, columns `(a, T, m)`, adversarial noise (period errors grow along
the manifold, `a`-`T` errors correlated row by row).  Chart scan: chi^2/dof
5.9 in the raw chart (rejected), 0.72 in the log chart, selected
automatically.  The symmetric Schur fit (every column noisy, none
privileged) is verified against explicit per-row KKT projections to 2e-14.
Slope d ln T / d ln a = +1.487 +/- 0.018; integer snap (3, -2, 0) at
chi^2 cost 0.7 against a budget of 9 (runner-up costs 157); constrained
refit `3 ln a - 2 ln T = -0.0013 +/- 0.0020`, i.e. `a^3/T^2 = 0.999`
AU^3/yr^2, constant included.  Forcing the mass column into the law costs
chi^2 = 661; the metric-blind ablation (covariances ignored) is biased by
3.4 honest sigma.

## Rung 2: two laws, one gauge (`two_laws.py`)

Four columns `(a, T, v, m)` with Kepler III and `v = 2 pi a / T` planted.
The noise-normalized scatter spectrum saturates twice: a codimension-2
constraint subspace.  New lesson: the SUBSPACE is physical, any particular
basis of it is gauge; the integer laws form a rank-2 lattice (8 passers in
the search ball, all with exponent 0 on the spectator `m`), and sparsity
fixes the basis to `a v^2 = 39.35` (constant snaps to `ln 4 pi^2`) and
`T v^3 = 245.1` (snaps to `3 ln 2 pi`), with the textbook pair certified as
one more gauge choice.  Neither generator was consciously planted; both are
true.  The joint GLS posterior of the two constants (correlation +0.89) is
pushed, sister-style, to a derived deliverable: the period and velocity at
Jupiter's semi-major axis, both covering the truth.

## Rung 3: a soft law (`soft_law.py`)

Same table as rung 1 but the relation is a population law: 15 percent
cosmic scatter planted on top of the measurement errors.  Verdict 1: the
exact-law gate REFUSES (chi^2/dof = 3.05 against a gate of 1.63) --
declaring a constraint would be a lie, and the machine says so.  Verdict 2:
adding the declared intrinsic-scatter block tau^2 to the metric (the
ln-determinant term identifies it) turns the refusal into a measured
softness: slope +1.540 +/- 0.033, snap to (3, -2, 0) at cost 1.9, and
ln-T-at-fixed-a scatter 0.121 +/- 0.023 against the planted 0.15.  Exact
laws are gated, soft laws are measured, and the two are never conflated.

## Rung 4: charts you extend, charts you fit (`latent_chart.py`)

Phase-space tables `(x, v)` with signed columns, so the log chart is
inapplicable (the scan says so and skips it).  For the undamped oscillator
the raw chart fails (chi^2/dof = 396) but a SQUARES chart, carried with
exact Gaussian moment corrections (debias by sigma^2, variance
4 x^2 sigma^2 + 2 sigma^4), saturates at 0.90: `x^2 + v^2 = 1.004`, energy
conservation from a bare table.  For the damped oscillator every dictionary
chart fails, and the escalation is a *latent* chart: rows modeled as
`g(t_i)` with a NestyNet G_Model surface, fitted by alternating LM on `g`
with per-row Gauss-Newton latent projections driven by the model's analytic
input gradients.  Residual RMS 0.68x the declared noise (chi^2 = 111 for
240 coordinates, inside the naive dof window left after absorption), while
the 0-dimensional alternative fails at 13.9x noise: the manifold dimension
is itself a measured, certified quantity.  The latent coordinate is pure
gauge, pinned to [0, 1] at the extreme rows.

## Why the covariances are the entry ticket

The x/y distinction of ordinary least squares dissolves into the covariance
pattern: a "y" is a column with noise, an "x" is a column whose variance is
zero, and the classical regression setup is the singular corner case of this
symmetric formulation.  The covariances are not bookkeeping, they are the
*metric*: a table with heterogeneous units has no natural notion of distance
to the manifold, and every downstream object (noise saturation, sloppiness,
the snap budget, the softness tau) is measured in the metric the user
declares.  The Schur elimination of the latent true positions is the
mechanism that carries that declaration into the fit, which is why the
handover contract must include the full covariances of every column.  The
rung-1 ablation shows the price of pretending otherwise, and each chart
transports the metric with it (delta method for log, exact Gaussian moments
for squares).

Two ledgers, kept separate across all four rungs: the *user* declares the
metric (measurement covariances, plus the intrinsic-scatter block when the
manifold is not exact); the *machine* declares its gauges (the scale of a
law vector, the GL(k) mixing of a constraint basis, the reparameterization
of a latent coordinate) and fixes each one explicitly (unit norm, integer
sparsity, two-point pinning).

## Scope

The discovery layer here is a deliberately small, self-contained miniature
of the abstraction machinery (nullspace scan -> chart selection -> integer
snap -> chi-square budget certificates).  The certified full pipeline
(kappa gates, mixing-tolerant snapping, finite-flow certificates) lives in
the sibling `NestyNet_abstraction` repository and consumes exactly the
objects this front end produces: a metric, a curvature-like operator, and
its near-null directions.  Remaining rungs for the target-less mode: laws
inside latent charts (run the lattice scan on the fitted surface), the
function-space sister on the latent chart, learned covariances when none
are declared (the belief-machine route), and a score/density mode for
tables that are clouds rather than manifolds.
