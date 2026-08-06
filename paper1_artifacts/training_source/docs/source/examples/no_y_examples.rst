Target-less Tables (Look Mummy, No y)
=====================================

The scripts in ``examples/look_Mummy_no_y`` prototype data-only
discovery of laws from raw tables with **no designated target column**:
the discovery routine receives only a table and its full per-row
measurement covariances.  The covariances are not bookkeeping, they are
the *metric*: the symmetric errors-in-variables treatment (every column
noisy, none privileged) turns the table's scatter into a curvature-like
object whose noise-saturated directions are candidate laws.  The
examples form a ladder; each is self-contained and prints its own
certificates.

``look_mummy_no_y.py``
----------------------

One exact law.  A synthetic planet table ``(a, T, m)`` with adversarial
correlated noise; chart scan (raw fails, log saturates), a symmetric
Schur fit verified against per-row KKT projections to machine precision,
an integer snap to ``(3, -2, 0)`` under a chi-square budget, and the
constrained refit ``a^3/T^2 = 1``: Kepler's third law, constant
included, with the mass column certified as a spectator.  A metric-blind
ablation shows the covariances are load-bearing.

``two_laws.py``
---------------

Codimension 2 and the basis gauge.  With ``(a, T, v, m)`` and two planted
laws, the integer laws form a rank-2 lattice: integer combinations of
laws are laws, so the constraint *subspace* is physical while any
particular basis is gauge.  Sparsity fixes the basis; the constants snap
to named values; and the joint constant posterior is pushed,
sister-style, to derived deliverables.

``soft_law.py``
---------------

Intrinsic scatter.  On a population relation the exact-law gate
correctly refuses; a declared, fittable intrinsic-scatter block in the
metric turns the refusal into a measured softness, with the planted
scatter recovered within its uncertainty.

``latent_chart.py``
-------------------

Charts you extend, charts you fit.  A squares chart (carried with exact
Gaussian moment corrections) discovers energy conservation for an
undamped oscillator; a damped spiral defeats every dictionary chart and
is fitted instead with a **latent chart**: rows modeled as ``g(t_i)``
with a NestyNet ``G_Model`` surface, alternating LM on the surface with
analytic-gradient Gauss--Newton projections of the per-row latents.  The
manifold dimension is itself a measured, certified quantity.
