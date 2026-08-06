# Statistical vertical accelerations from the collisionless Boltzmann equation

A mock demonstration that the observable in a Galactic vertical-acceleration
measurement is a **ratio of derivatives of a fitted phase-space surface**, and
that NestyNet's analytic, derivative-gap-certified gradients recover it with
honest, propagated uncertainties.  This is the physical realization of the
paper's thesis: *derivatives you can certify*.

## Why this is the right problem

Given an equilibrium stellar population, the stationary collisionless Boltzmann
equation (CBE) fixes the vertical acceleration through
```
    v df/dz + K_z(z) df/dv = 0      <=>      v d(ln f)/dz + K_z(z) d(ln f)/dv = 0.
```
So `K_z(z)` is a ratio of **phase-space log-gradients of the distribution
function** -- and the DF *normalization cancels*.  No stellar density is needed;
the method routes around the selection-function graveyard that sinks Jeans-style
`rho(z)` approaches.  (The velocity gradients are also selection-immune when the
selection is velocity-independent, as Gaia's essentially is.)

The measurement is therefore exactly a "differentiate a noisy tabular surface"
problem, which is NestyNet's home turf, and the derivative-gap law is the
guarantee that the extracted gradients are signal, not noise amplification.

## What `mock_vertical_cbe.py` does

Mock physics: a 1D self-gravitating isothermal slab.  Stars are drawn from the
stationary DF `f = n0 exp(-(v^2/2 + Phi(z))/sigma^2)` with
`Phi(z) = 2 sigma^2 ln cosh(z/a)`, so the density is `rho ~ sech^2(z/a)` and the
**truth** is `K_z(z) = -(2 sigma^2/a) tanh(z/a)`.  Because `f = F(E)`, the CBE
holds exactly.

Pipeline (density-free):
0. **capacity by rule**: the segment count is *selected*, not tuned.  Default
   (`choose_segments_cbe`, `--capacity cbe`) selects by the *held-out CBE residual*
   -- capacity chosen by the derivative you are about to measure.  It composes with
   the classical value discrepancy principle (`--capacity value`, `choose_segments`):
   discrepancy finds the value-adequate band, the CBE residual resolves its small
   edge (see Result).  Both are data-only.
1. bin `(z, v)` -> log-counts, **Poisson-weighted** (`sigma = 1/sqrt(N)`) and
   **ln-bias-corrected** (`y = ln N + 1/(2N)`, since `E[ln N] ~ ln(mu) - 1/(2mu)`),
   fit `g_hat = ln f_hat` as a NestyNet segmented surface (`G_Model`, analytic
   `grad`/`grad_grad`);
2. per-z-bin **generalized least squares** of the CBE (linear in `K_z`, so no
   ill-conditioned pointwise ratio):
   `K_z(z_j) = - sum_i v_i g_z,i g_v,i / sum_i g_v,i^2`;
   the Option-A hierarchy also solves a smooth coefficient field
   `K_z(z) = sum_l beta_l B_l(z)` from the same rows, and compares it with a
   second-rung solve that adds the differentiated CBE
   `v g_zz + K_z' g_v + K_z g_zv = 0`;
3. Option B fits separate tracer-population DFs `g_p(z,v)` but stacks their CBE
   rows into one shared `K_z(z)` solve; the cross-population scatter of the
   independently recovered forces is a data-only diagnostic for
   population-dependent model-class bias;
4. errors: a **disjoint split-half** (`Var(K_z^A - K_z^B) = 4 Var_fullN`) for the
   data-only statistical sigma -- which doubles as the overfit detector -- plus a
   mock-calibrated systematic floor (a bootstrap is kept alongside, and is shown
   to be optimistic);
5. a derivative-gap **certificate**: on the mock we know the truth, so we check
   the fit's gradient error against the interpolation bound
   `||grad e|| <~ sqrt(||e|| * |e|_{H2})`.

## Run

```bash
python examples/Gaia/mock_vertical_cbe.py            # ~2-3 min, default = cbe rule, three PNGs
python examples/Gaia/mock_vertical_cbe.py --nstars 200000 --nboot 4   # quick
python examples/Gaia/mock_vertical_cbe.py --capacity value   # classical discrepancy baseline
python examples/Gaia/mock_vertical_cbe.py --npop 2 --no-certificate --nboot 0 --nsplit 0   # Option B smoke
python examples/Gaia/mock_vertical_cbe.py --no-certificate --nboot 0 --nsplit 0 --output-dir /tmp/gaia_cbe_smoke
```

Two capacity rules are available.  `--capacity cbe` (default) selects segments by
the *held-out CBE residual* -- fit on one half, solve K_z, score `v g_z + K_z g_v`
on the other half -- i.e. capacity chosen by the derivative you are about to
measure.  `--capacity value` is the classical discrepancy principle on the *value*
fit (grow segments until held-out value chi2/dof ~ 1), kept as the referee-familiar
baseline.  They compose: discrepancy finds the value-adequate band, the CBE
residual resolves its small edge (see Result).

**Real-data circularity guard.** On a stationary mock the CBE residual is pure fit
error, so selecting on it is safe.  On *real* Gaia data the CBE residual also
contains the disequilibrium/phase-spiral signal (the part odd under
`(z, v) -> (-z, -v)`), so minimizing the full residual would tune the fit toward
*hiding* disequilibrium.  The fix is to select capacity on the **even-parity
component only** and measure disequilibrium on the **odd component the selector
never saw** -- the demo flags this at the selection site; it is a no-op here
because `f` is exactly even.

Outputs `kz_recovery.png` (recovered `K_z(z)` +/- bootstrap band vs truth),
`certificate.png` (gradient error vs the interpolation bound as the sample grows),
`kz_tower.png` (the smooth coefficient-field comparison for Option A), and, when
`--npop > 1`, `kz_population.png` (the shared-force population hierarchy).

## Option A: smooth force and differentiated-CBE tower

The original estimator is still the piecewise-constant per-bin GLS.  The tower
diagnostic adds two smooth B-spline solves:

* `smooth-r0`: solve `K_z(z)=sum_l beta_l B_l(z)` from the original CBE rows
  `v g_z + K_z g_v = 0`;
* `smooth-r0+d1`: add the `z`-differentiated rows
  `v g_zz + K_z' g_v + K_z g_zv = 0`, which constrain the density-sensitive
  derivative `K_z'` without finite-differencing the binned force points.

Useful controls:

```bash
python examples/Gaia/mock_vertical_cbe.py \
  --tower-basis-dim 8 --tower-degree 3 --tower-d1-weight 1.0
```

The printed diagnostics report CBE-row RMS, `K_z` RMS, and `dK_z/dz` RMS against
the mock truth.  The differentiated rung is intentionally exposed with
`--tower-d1-weight`: it is the experimental density rung, not a hard-coded new
paper number.

## Option B: population hierarchy

Multiple tracer populations are independent DFs in the same potential.  The mock
therefore draws populations with different tracer dispersions, fits a separate
`g_p(z,v)=ln f_p(z,v)` for each one, and solves a shared force field by stacking
their CBE rows:

```text
r_ip = v_ip g_z,ip + K_z(z_ip) g_v,ip.
```

Useful controls:

```bash
python examples/Gaia/mock_vertical_cbe.py \
  --npop 2 --pop-sigmas 0.85,1.15 --no-certificate --nboot 0 --nsplit 0
```

The population diagnostics report each population's independent `K_z` RMS, the
shared-stack `K_z` RMS, and the per-bin cross-population scatter.  With
`--nsplit > 0`, the code also subtracts the split-half statistical variance and
prints the excess scatter.  This is deliberately framed as a data-only
systematic **diagnostic**: it catches population-dependent projection bias, while
common-mode selection, extinction, model-class, or disequilibrium errors still
need the existing mock/model/parity axes.

## Result (default run, 5e5 stars; ~2-3 min)

* **Capacity is selected by the physics, not tuned.** The default derivative-space
  rule (`--capacity cbe`) robustly picks **S = 4 segments** (3/3 seeds) by
  minimizing the held-out CBE residual.  This is a *corollary of the interpolation
  law*: among value-adequate fits `||e||` is pinned at the noise floor, so
  `||grad e|| ~ sqrt(||e||_floor * |e|_H2)` grows with any injected curvature, and
  the derivative-optimal capacity is the *small edge* of the value-adequate band.
  The measured CBE sweep is exactly that fingerprint -- a flat plateau (S=2,3,4
  equivalent) then a sharp rise for S >= 6.
* **It composes with the value rule and beats it on the derivative.** The classical
  value discrepancy rule (`--capacity value`) picks **S = 8** -- also value-adequate
  (chi2/dof ~ 1), a clean elbow, indistinguishable from S=4 *in value space*.  But
  S=8 and S=4 differ 2x in the derivative: the derivative-space rule **halves the
  K_z RMS, 0.032 -> 0.015** (robust across seeds).  The surplus segments in S=8 add
  pure gradient-estimator *variance* (the halving is dominantly statistical; the
  systematic is ~flat), which a hard value-chi2 threshold cannot distinguish but the
  cross-validated CBE residual can.  Slogan: **choose capacity by the physics
  residual you will measure, not the value chi2.**
* **K_z recovery.** In the fit window `|z| <= 1` (truth spanning `[-1.4, 1.4]`),
  K_z is recovered with **RMS ~0.015, wings included** -- the ln-Poisson debias
  removed the wing bias (it was `E[ln N]` curvature, not softplus saturation).
* **The certificate is near-tight** (ratio ~1.0 across all N): the gradient error
  tracks the interpolation bound -- "the error bar knew", a plot no flow-based
  estimator can produce.  After weighting the ratio -> 1.0; the earlier 0.5-0.8 was
  mis-weighting, not binned anisotropy -- rule-sized weighted fits are narrow-band,
  the law's tight regime.
* **Honest error budget.** RMS ~0.015 decomposes into a *statistical* ~0.011 and a
  *systematic* ~0.011.  The statistical part is data-only -- the **disjoint
  split-half** (`Var(K_z^A - K_z^B) = 4 Var_fullN`), which doubles as the overfit
  detector.  The systematic is a coherent model-class derivative bias in the
  structured bins, **invisible to any resampling** (bias, not variance -- the
  biased bins are the *stable* ones).  The *tight* certificate validates it on the
  mock (ratio ~1); on real data the tight form is unavailable (it needs `|e|_{H2}`
  = truth), **but the bound survives on data alone** via the curvature-budget triangle
  inequality `|e|_{H2} <= ||grad^2 g_hat|| (analytic) + prior bound on
  ||grad^2 g_true||` (scale `sigma_z(z)` from data second moments), and the
  split-half extends to the H2 norm -- so only the *bias* part of the certificate
  is not data-only, not the whole thing.  **Coverage still sits ~50%**: the
  derivative-space rule lowers the error *scale* but the systematic (now `~=` the
  statistical sigma) is untouched.  Calibrating it per-bin without the truth is the
  follow-up's crux -- and the S=2 plateau floor identifies exactly what it is: the
  truth-to-model-class projection distance (the quantity a model-class ensemble
  estimates on real data).  The figure shows statistical bars plus the
  mock-calibrated systematic band.

## Honest findings (what a de-risking prototype is for)

* **Capacity is a rule now, not a dial.** Two data-only rules *select* the segment
  count: the value discrepancy principle (S=8) and the derivative-space CBE residual
  (S=4, default) -- they compose, discrepancy finding the value-adequate band and
  the CBE residual its derivative-optimal edge.  Weighting changed the answer too --
  the mis-weighted fit needed 40 segments.
* **The ln-Poisson bias masqueraded as model error.** Most of what first looked
  like softplus under-saturation in the wings was the z-dependent `E[ln N]` bias;
  `y = ln N + 1/(2N)` removed it.  The `|z| <~ 1` window remains, but for the
  physical reason (1D CBE / radial coupling), not a fitting artifact.
* **Data-only UQ has a hard floor, and it is the systematic, not the statistics.**
  The disjoint split-half gives an honest statistical sigma and a data-only
  overfit detector, so the *statistical* budget is solved.  The residual
  coverage gap is a coherent model-class derivative bias, comparable in size to
  the statistical error, that no resampling can see (the biased bins are the
  stable ones).  The derivative-gap bounds it **on data alone but conservatively**
  (the curvature-budget triangle inequality above); the *tight* per-bin bound
  needs the truth.  So calibrating that systematic *tightly* per-bin without the truth
  is the genuine open problem -- the core of the follow-up paper, not a prototype
  patch.
* **Two error budgets, not one.** The derivative-gap certifies *fit vs
  fitted-function* (statistical).  It is structurally blind to *fitted-function
  vs true-physics* systematics -- above all **measurement-error deconvolution**,
  which smooths `f` and flattens the very gradients being measured.  A real
  analysis needs both the certificate *and* an injected-error mock panel.

## Path to a real measurement (a separate ApJ paper)

The mock here is the Paper-1-grade demonstration.  A real Gaia RVS measurement
adds: the selection *slope* `d ln S/dz`, error deconvolution (the dragon above),
the `|z| <~ 1 kpc` cap of the 1D approximation, and the CBE residual field as a
*disequilibrium* science product (the phase spiral falls out of the same solve).
The natural growth path is the 4D axisymmetric `f(R, z, v_R, v_z)`, where
flow-based derivative quality degrades exactly as NestyNet's does not.
