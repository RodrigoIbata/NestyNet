# The sister model: MCMC-grade uncertainty from a converged fit, in one line

Any converged NestyNet fit can be turned into a *generative sister model*:

```python
from nestynet.stat import SisterModel
sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior")
```

That single line builds the function-space posterior of the fit from the
converged Jacobian and Gauss-Newton curvature (no iterative MCMC and no
chain).  The sister then delivers, in milliseconds:

- **coherent function draws** whose derivatives and integrals are meaningful,
- **pushforward posteriors** for any derived quantity (values, slopes,
  integrals, nonlinear combinations), fully correlated because every
  deliverable is computed from the same draws,
- **one-curvature-solve intervals** for any scalar
  (`sigma_M^2 = m^T H^+ m`), no draws needed,
- **uncertainty eigenfunctions**: the few coherent deformations that carry
  the entire error budget,
- **a self-check** (`tangent_adequacy`) that flags, *before* you trust a
  single interval, the directions where the linearized posterior is not
  adequate.

The theory, validation against exact-posterior and MCMC references, and an
800-parameter application are in Paper II of the NestyNet series.

## Requirements

None beyond NestyNet itself: the statistical layer ships with the package
as `nestynet.stat`.  (The Paper II validation suite -- exact spline
posteriors, MCMC references, sealed numerical artifacts -- lives in the
sibling repository `NestyNet_stat`, which builds on this layer.)

## Examples

| Script | What it shows | Runtime |
|---|---|---|
| `sister_minimal.py` | noisy emission line -> noise-level fit -> profile band, centroid, and integrated-flux posterior | seconds |
| `sister_derived_quantities.py` | one certified draw set -> correlated centroid, flux, width, and line-power posteriors, plus a rank-cutoff audit | seconds |
| `sister_trust_but_verify.py` | the tangent-adequacy self-check on stationary modest and deliberately over-parameterized fits | seconds |

All three scripts use fixed seeds.  The first two also print whether their
known truths are covered by the reported intervals.
