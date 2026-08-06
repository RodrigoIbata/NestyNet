The Sister Model: Uncertainty from a Converged Fit
==================================================

Any converged NestyNet fit can be turned into a *generative sister
model* in one line::

   from nestynet.stat import SisterModel
   sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior")

The sister is the function-space posterior of the fit, built from the
converged standardized Jacobian and the Gauss--Newton curvature
``H = J^T J + P`` (with ``P`` any explicit prior; transient LM damping is
never part of ``H``).  No chains are run and nothing is sampled in
parameter space during construction: one eigendecomposition at
convergence prices every subsequent query.

What the sister delivers
------------------------

* **Coherent function draws**: ``sister.function_draws(grid, n=...)``
  returns whole-profile draws whose derivatives and integrals are
  meaningful, because each draw is a coherent smooth curve rather than
  a set of pointwise error bars.
* **Pushforward posteriors**: ``sister.push(fn, n=...)`` propagates the
  same draws through any derived quantity (values, slopes, integrals,
  nonlinear combinations).  Because every deliverable is computed from
  the same draws, their joint correlations come for free.
* **One-solve error bars**: ``sister.scalar_std_from_gradient(m)``
  prices any scalar with gradient ``m`` through a single curvature
  solve, ``sigma_M^2 = m^T H^+ m``, with no draws at all.
* **Uncertainty eigenfunctions**: ``sister.uncertainty_modes(...)``
  returns the few coherent deformations that carry the error budget.
* **Self-checks**: ``sister.curvature.stationarity(z)`` certifies that
  the fit is at a stationary point of its objective, and
  ``tangent_adequacy`` flags directions in which the linearized
  posterior should not be trusted, *before* you trust an interval.

Flavors and priors
------------------

Two draw flavors are supported.  The ``"posterior"`` flavor uses
``Cov = H^+``; the ``"bootstrap"`` flavor uses ``Cov = H^+ J^T J H^+``.
They differ whenever the prior matters.  For evidence-regularized fits,
recover the persistent prior from the fitted optimizer and pass it in::

   from nestynet.stat import evidence_prior_precision
   P = evidence_prior_precision(opt, model)
   sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior",
                                 prior_precision=P)

Pass the prior for the bootstrap flavor too: on an evidence-regularized
fit the data-only curvature can be singular, and omitting ``P`` inflates
the bands.

Orderings
---------

Parameter draws, prediction Jacobians, and priors are all in the
adaptor-facing **OSTP** order (see :doc:`parameter_ordering`), not the
model's native TSOP storage order.  Convert only through
``nestynet.adaptors.param_order``.

Example
-------

A complete small example (fit a noisy emission-line spectrum, build the
sister, and obtain a profile band plus centroid and integrated-flux
posteriors) ships as ``examples/stat/sister_minimal.py``; see
:doc:`/examples/stat_examples` for the full set.  The validation suite
(exact spline posteriors, MCMC references, sealed numerical artifacts)
lives in the sibling repository ``NestyNet_stat``.
