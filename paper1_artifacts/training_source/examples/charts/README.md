# Chart discovery examples

Demos for `nestynet.charts`: surrogates that discover their own input
coordinates. Core code lives in `nestynet/charts/`; tests in
`tests/chart_tests/`. These scripts are the demo layer.

## The problem they dramatize

Fitting a long, densely sampled oscillatory record (here: 30 years of daily
samples of an asteroid-like velocity channel, ~7 orbital periods) with a
plain 1D-in-time model hits a wall: with one input dimension every segment's
K-vector is a scalar, segments crowd into collinearity, and adding capacity
makes things WORSE. The finite-difference baseline (np.gradient at daily
cadence, relative error ~5e-6 on accelerations) is quietly hard to beat.

Lifting time onto a discovered circle (cos M, sin M with M = omega*t) fixes
both diseases at once: all periods overlay on one traversal, and K-vectors
get a 2D space. The frequency is estimated from the data (windowed-FFT
matched filter) and refined to ~1e-9 by Gauss-Newton THROUGH the fit. Time
derivatives return exactly by chain rule. Result (full scale, blind): the
discovered-chart surrogate's analytic acceleration beats the FD baseline.

## Scripts

- `demo_kepler_chart_discovery.py` — the blind loop end to end
  (`discover_charted_model`), with three cases: `kepler` (must find the
  circle and beat FD), `control` (aperiodic; must find nothing), `torus`
  (an added incommensurate frequency; multi-circle discovery). Add
  `--quick` for a ~1-minute run.
- `demo_key_sharpness.py` — the selection principle (`key_sharpness`): the
  right transformation is a key in a flexible lock. Profiled validation
  loss vs chart-parameter perturbation is flat at every scale for a wrong
  key and develops a well for a right one; the certificate is
  (C_max, delta*) = (fraction of the signal unlocked, identifiability
  scale). Measured at full scale: true key C ~ 1e6 at delta 0.1; wrong key
  flat to four digits.
- `kepler_orbit_utils.py` — exact two-body generator + the FD baseline.

## Reference result (2026-08-03, full scale, blind)

With best-of-N restarts (LM basins are seed-sensitive), key-sharpness
primitive selection, and the deck-symmetry quotient as backstop, the full
demo discovers (n, 2n) with omega = n to 1e-9 and reaches value relRMSE
1.4e-8, acceleration 9.6e-8 vs the finite-difference baseline 5.3e-6 --
a 56x margin, blind. Runtime ~13 min on CPU.

The continuous-symmetry counterpart (scaling/exponential structure via the
GS determining operator) lives in NestyNet_SR as
`nestynet_sr.sr_gs.chart_bridge.scan_and_compile_charts`, which compiles
certified generators into the WarpChart family defined here.
