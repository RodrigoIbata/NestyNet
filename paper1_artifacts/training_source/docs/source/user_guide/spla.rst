SPLA Preconditioner
===================

SPLA (Segment-Native Preconditioning Linear Algebra) is a preconditioner for the
Levenberg-Marquardt (LM) linear solves that exploits the specific structure of
segmented networks. It is used automatically by the ``explicit`` and
``matfree`` LM strategies; you normally interact with it only through a few
configuration switches.

Why a structured preconditioner
-------------------------------

Each LM iteration solves the (possibly weighted, damped) normal equations

.. math::

   (\mathbf{J}^\top \mathbf{W} \mathbf{J} + \lambda \mathbf{D}_{\rm lm})\, h
     = -\mathbf{J}^\top \mathbf{W} r .

For large models a direct factorization is too expensive, so the system is
solved with preconditioned conjugate gradient (PCG). PCG is only practical with
an effective preconditioner, and difficult scientific targets induce strongly
correlated parameter directions that generic diagonal preconditioners handle
badly.

The key structural fact is that, for a segmented model, the weighted residual
parameter Jacobian can be partitioned into disjoint segment parameter blocks.
The Gauss-Newton matrix then splits into a **block-diagonal** part and an
off-block correction:

.. math::

   \mathbf{J}^\top \mathbf{J} = \mathbf{G} + \mathbf{E},
   \qquad
   \mathbf{G} = \sum_s \mathbf{K}_s^\top \mathbf{D}_s^2 \mathbf{K}_s,
   \qquad
   \mathbf{E} = \sum_{s \neq t} \mathbf{K}_s^\top \mathbf{D}_s \mathbf{D}_t \mathbf{K}_t .

The block-diagonal base :math:`\mathbf{M}_0` is cheap to apply.  When complete
weighted residual parameter rows are available, SPLA can also compute a
rigorous conservative leverage-overlap certificate for the normalized
off-block correction.  The cheap gate statistic described below is only a
heuristic regime signal.

Overlap diagnostics
-------------------

For one LM linearization in solved coordinates, write

.. math::

   \mathbf{A} = \widetilde{\mathbf{J}}^\top \widetilde{\mathbf{J}} + \lambda \mathbf{D},
   \qquad
   \mathbf{M}_0 = \operatorname{blockdiag}(\mathbf{B}_s).

The rigorous diagnostic computes row leverage values

.. math::

   \gamma_{\alpha,s}^2 =
      j_{\alpha,s}\,\mathbf{B}_s^{-1}\,j_{\alpha,s}^\top

and accumulates the conservative envelope

.. math::

   \rho_{\rm lev} =
      \max_s \sum_\alpha \gamma_{\alpha,s}
      \left(\sum_t \gamma_{\alpha,t} - \gamma_{\alpha,s}\right).

When :math:`\rho_{\rm lev} < 1`, the block-diagonal comparison is certified.
When :math:`\rho_{\rm lev} \ge 1`, the certificate is inconclusive; it is not a
proof that the preconditioner is poor.

Automatic optimistic-centered controller
----------------------------------------

The production controller is optimistic-centered.  Direct factorization, base
PCG, hard-block, and hard-Schur are competing shortcuts or fallbacks; the
ordinary accelerative path is a small proposal space, Galerkin salvage where
available, fixed SPD balancing, and true nonlinear objective verification.

SPLA still exposes several algebraic variants, selected partly by a cheap
gate-participation heuristic ``rho_gate`` and partly by measured remaining
work:

* **Base** -- diagonal inverse or, when full weighted residual rows are
  available, exact segment block-Jacobi inverse.
* **Optimistic balancing** -- a fixed SPD coarse-space preconditioner for
  ordinary PCG, built from broad Ritz, recycled, accepted-step,
  preconditioned-residual, and certified collision proposals.  Inexact
  optimistic steps are judged by the nonlinear LM objective and are not labelled
  residual-certified unless the fresh full residual satisfies the requested
  tolerance.
* **Certified collision/Ritz balancing** -- the same balancing algebra, but
  with current-operator interval certification for the admitted modes.
* **Hard block / hard Schur** -- production hard-coordinate routes.  These stay
  dormant unless the cost gate has evidence of localized expensive base-PCG
  behavior and a production selected-normal backend, or an explicit validation
  oracle, is available.

The surrogate

.. math::

   \rho_{\rm gate} = \operatorname{quantile}\left[
     \frac{\left(\sum_s |a_{os} g_{os}|\right)^2}{\sum_s (a_{os} g_{os})^2} - 1
   \right]

is computed in :math:`O(N_{\rm out} \cdot S)` from quantities already cached in
the forward pass and serves as a regime selector. It is not a spectral bound.
The right-hand-side residual diagnostic ``eta_dir`` is also directional: it may
drive solve-local acceptance and budgets, but it is not a global condition
number certificate.

Exact segment-block bases are certified only when the active runtime blocks
come from the full weighted row construction. The sampled provider-cache
fallback is labelled as sampled and is not reported as certified. Runtime
gamma-graph aggregation of exact blocks is opt-in.

The adaptive spectral (Nystr\"om) level
---------------------------------------

On smooth scientific targets the workhorse route inside automatic SPLA
is spectral: an adaptive randomized Nystr\"om preconditioner built by
sketching the damping-whitened operator with analytic
Jacobian-vector / vector-Jacobian probes.  The sketch rank is self-tuned
against the damping (doubling until the retained spectral tail drops
below the damping scale, or a rank cap is reached), so it tracks the
operator's effective dimension with no user input.  The sketch and its
eigenfactorization are independent of the damping and are cached per
linearization, so a rejected LM step costs only a refresh of the shift
diagonal.  Steps returned by this level are subject to the same residual
and objective tests as every other route, with fall-through to the
segment-native levels on failure.  The construction, its guarantees, and
its measured behavior at scale are developed in the companion note to
Paper I of the NestyNet series.

Using SPLA
----------

SPLA is active by default for the matrix-free and explicit strategies::

   cfg = nestynet.optimizer.LMConfig(LM_strategy='matfree')
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(), [residuals], cfg=cfg
   )

The thresholds between regimes and the choice of low-rank columns (literal
hinge columns or a curvature-aligned randomized range finder, e.g. Ritz
vectors) are configurable through ``LMConfig``. In strongly damped regimes the
solver automatically falls back to a Jacobi-type preconditioner.

The canonical runtime status fields are:

* ``spla_spectral_status`` -- ``none``,
  ``represented_modes_certified``, or ``leverage_envelope_certified``.
* ``spla_route_status`` -- ``optimistic_balancing``, ``base``,
  ``hard_block``, ``hard_schur_exact_elimination``, or ``direct``.
* ``spla_linear_status`` -- ``none``, ``residual_certified``,
  ``forcing_satisfied``, ``inexact_unenforced``, or ``residual_failed``.
* ``spla_step_status`` -- ``not_evaluated``,
  ``nonlinear_decrease_accepted``, ``sufficient_decrease_accepted``,
  ``line_search_accepted``, or ``rejected``.

Older ``spla_solve_status`` values may still appear as compatibility aliases;
new benchmark interpretation should use the four canonical fields.

Certified hinge-coarse launch envelope
--------------------------------------

The design-complete SPLA controller is selected with::

   cfg = nestynet.optimizer.LMConfig(
       LM_strategy="matfree",
       spla_enable=True,
       spla_mode="certified",
       spla_base="segment_block",
       spla_legacy_projected_deflation=False,
       spla_segment_block_graph_aggregate_enable=False,
   )

For performance claims, keep the first campaign inside the supported envelope:

* standard single-layer ``SegmentedAdaptor`` softplus models;
* exact segment-block metrics, with ``state["spla_segment_block_exact"] is True``;
* positive LM damping and fixed active solve coordinates for a run;
* graph aggregation disabled unless explicitly testing aggregation;
* recycling disabled until recycled-direction behavior is the target;
* generic Ritz fallback enabled only with explicit setup budgets.

The following route labels are intended to be unambiguous in ``optimizer.state``:

* ``certified_block_base`` -- theorem-backed block-base PCG, accepted only from
  a valid leverage certificate such as ``rho_lev(lambda) <= spla_certified_base_tau``.
* ``exact_block_base`` -- rank-zero exact segment-block PCG. This is the
  correct no-candidate baseline for certified mode, but it is not a certified
  coarse-space speedup by itself.
* ``dense_oracle_*`` -- the corresponding route used a dense residual-row
  product oracle. These rows are useful as small-system validation, but are not
  production theorem-backed speedup evidence.
* ``analytic_collision_balancing`` -- theorem-backed fixed SPD balancing from
  hinge candidates that survived current-``A_lambda``, current-``B_lambda``
  certification.  A mode is counted as certified only when its generalized Ritz
  residual interval lies outside the target band, not merely when ``theta`` is
  outside the band.
* ``analytic_collision_recycled_balancing`` -- the same certification after
  current-coordinate recycled candidates are merged with collision candidates.
* ``generic_ritz_balancing`` or ``generic_ritz_balancing_retry`` -- certified
  balancing from the exact-``B`` generic Ritz fallback. This is a safety net for
  small or budgeted hard spectra, not a broad large-scale speed claim by itself.
* ``cost_skipped_block_base`` -- candidates were valid enough to consider, but
  the setup cost model predicted SPLA was not worth building.
* ``heuristic_block_base_fallback`` -- block-base PCG was used without a
  theorem-backed certificate for the branch.

Dense-oracle paths are valid as small-system references, but they should be
reported as dense-oracle validation rather than scalable production evidence.
The scalable claim requires streaming product/block construction; if the dense
oracle is the only available product path, the run is a controlled validation
case. The direct-vs-matfree benchmark leaves dense-oracle products disabled by
default; pass ``--spla-dense-oracle`` only for small-system oracle checks.

Provider hooks for production hard routes
-----------------------------------------

Production hard-block and hard-Schur routes require provider-native selected
principal Gram assembly.  A segmented provider should expose the following SPLA
hooks, either directly or through its adaptor wrapper:

* ``spla_solver_blocks(cache, solved_context)`` -- block identities and global
  solve-coordinate parameter indices.
* ``spla_selected_normal(cache, selected, ...)`` -- dense selected principal
  normal block :math:`J_H^\top W J_H` for arbitrary selected solver blocks,
  including cross-block couplings, without one JVP per hard coordinate.
* ``spla_diag_jtj(cache, ...)`` -- active diagonal normal estimate for damping,
  scaling, and diagnostics.
* ``spla_normal_matmat(cache, V, ...)`` -- batched normal products for proposal
  and certification spaces.
* ``spla_atomic_hinges(cache, solved_context)`` -- hinge descriptors for
  collision proposals when the model family supports them.
* ``spla_cache_semantics(cache)`` -- cache identity, active-map, weighting, and
  supported-hook metadata.

If ``spla_selected_normal`` is unavailable, production hard routes fail closed
unless ``--spla-hard-route-allow-generic-products`` or
``--spla-hard-route-allow-dense-oracle`` is passed for validation.  The campaign
report records the backend kind, selected-normal batch count, and principal
assembly source so a hard-route speed claim can be separated from an oracle
check.

Claim categories
----------------

Use the route label, product context, and certified-label fields to classify
benchmark rows before making claims:

.. list-table::
   :header-rows: 1

   * - Category
     - Required evidence
     - Permitted claim
   * - Theorem-backed SPLA
     - ``certified_block_base`` with a valid base certificate, or
       ``analytic_collision_balancing``,
       ``analytic_collision_recycled_balancing``,
       ``generic_ritz_balancing``, or
       ``generic_ritz_balancing_retry`` with current interval-certified coarse
       modes.
     - Certified route, residual, and preconditioner behavior. Wall-clock
       speedups additionally require a pinned data benchmark against SPLA-off.
   * - Dense-oracle validation
     - ``dense_oracle_*`` routes, or exact products or block metrics came from
       dense row assembly on a small system.
     - Algebra, route-label, and residual validation only; not a scalable speed
       claim.
   * - Exact-B baseline
     - ``exact_block_base`` with ``state["spla_segment_block_exact"] is True``.
     - Rank-zero segment-block PCG baseline; useful for ablations, not evidence
       that SPLA coarse-space discovery succeeded.
   * - Heuristic or fallback
     - ``heuristic_block_base_fallback``, ``cost_skipped_block_base``,
       ``geometry_preflight_plain_pcg``, sampled/inexact block metrics, or
       ``spla_certified_label_ok == 0``.
     - Diagnostic or baseline behavior only.
   * - Unsupported
     - Product, geometry, block, provider, or certification unavailable reasons
       are present.
     - Coverage gap with a machine-readable reason.

Exact Gauge Policy
------------------

Canonical affine softplus initializers can create exact duplicate or exact
opposed hinge gauges. SPLA prunes those structural gauge proposals before coarse
certification, and the runtime optimizer also installs exact equality
constraints after accepted updates when
SPLA is enabled, ``spla_gauge_policy_enable=True``, and
``spla_gauge_policy="fixed_constraints"``.

The policy is exact-only. Coincident affine duplicates tie their affine
coordinates to an anchor and freeze non-anchor amplitudes at the accepted value.
Opposed affine groups keep the anchor affines exactly opposed and freeze one
live amplitude. The constraint right-hand side is computed from the accepted
parameter vector, so installing the policy preserves the represented function
while removing the structural tangent from later LM systems. Constraint changes
clear projected SPLA caches and recycled coarse spaces.

Useful diagnostics include ``spla_gauge_active``,
``spla_gauge_constraint_rows_rank``, ``spla_gauge_duplicate_groups``,
``spla_gauge_opposed_pairs``, ``spla_gauge_reason``, and
``spla_gauge_unsupported_reasons``. Near-collisions are not constrained by this
policy; they remain proposal candidates and must pass the current
``A_lambda``/``B_lambda`` certification.

Useful unsupported or fallback reasons are published under state keys such as:

* ``spla_product_context_unavailable_reason``;
* ``spla_segment_block_exact_unavailable_reason`` or
  ``spla_segment_block_inexact_reason``;
* ``spla_collision_unavailable_reason``;
* ``spla_recycled_projected_screen_unavailable_reason``;
* ``spla_joint_certification_unavailable_reason``;
* ``spla_ritz_fallback_unavailable_reason`` and
  ``spla_ritz_fallback_budget_reason``;
* ``spla_balancing_fallback``.

Benchmarking
------------

The current benchmark harness is
``examples/fitting/benchmark_direct_vs_matfree.py``.  Its output files use
the ``direct_vs_matfree_speedup.*`` prefix.  The normal time-to-target run
compares direct solve, matrix-free automatic SPLA, and matrix-free SPLA-off
baselines with shared initialization and thread settings.  The automatic row is
the optimistic-centered controller; strict-certified and legacy optimistic rows
are diagnostic ablations.

For a fast frozen-LM controller audit, run for example::

   python examples/fitting/benchmark_direct_vs_matfree.py \
       --frozen-lm-only --frozen-lm-fixtures all --num-threads 1 \
       --campaign-report auto

This writes ``direct_vs_matfree_speedup_frozen_lm.csv`` and
``direct_vs_matfree_speedup_frozen_lm_summary.csv``.  These synthetic
fixtures are route and iteration-count checks: exact coincident collision,
near-coincident collision, opposed/mirror collision, an exact two-ended generic
Ritz fallback case, and high-damping certified block-base skip.  Small synthetic
wall times are dominated by setup and Python overhead; use the normal data
benchmark for wall-clock claims.

Frozen-LM assertions run in strict mode by default. The harness raises if an
SPLA-on fixture lacks certified route evidence, misses the requested true
residual tolerance, fails to reduce PCG iterations on collision fixtures, fails
to recover the broad-Ritz stalled residual, or routes the high-damping case
through anything other than ``certified_block_base``. Use
``--frozen-lm-assertions warn`` to write the CSVs while reporting failures, or
``--frozen-lm-assertions off`` for raw telemetry only.

The step CSV reports the main controller diagnostics needed to audit a run:
``lambda``, ``lambda/medJ``, route label, ``rho_lev``,
``r_tau_Z(lambda)``, candidate rank, provisional rank, admitted rank, setup
time, PCG time, PCG iterations, product counts, base-preconditioner apply time,
balancing apply time, and final true residual.
If a PCG or Lanczos pilot has already run, its time is reported separately; the
build/skip decision compares remaining costs because the pilot cost is common
to both alternatives.

The benchmark also reports ``spla_certified_label_ok`` and
``spla_certified_label_reason``. A certified label is accepted only when the
runtime route is theorem-backed: either a valid base certificate is present, or
the current coarse modes were admitted by the full certification path. Otherwise
the row is explicitly marked as a fallback route.

The optional ``--campaign-report auto`` flag writes a Markdown report beside
the benchmark outputs. It repeats the command, route labels, certification
status, route status, linear status, step status, optimistic proposal rank and
source mix, certified rank, residual debt, objective-verified inexact status,
selected-normal backend, data benchmark rows, direct-vs-automatic speedups,
SPLA-off-vs-automatic speedups, and the promotion rule for separating
theorem-backed, dense-oracle-only, optimistic-inexact, and fallback results.

For pb011 and pb029 canaries, first read the report's ``Automatic Canary
Acceptance`` section.  It must make clear whether the automatic route used
direct, optimistic balancing, base, hard-block, or hard-Schur.  Hard routes are
allowed to remain dormant on these canaries when the selected-normal backend or
cost gate says they are not justified.  A broad-Ritz/recycle speedup should be
claimed from the automatic row only; the legacy optimistic flag is an ablation
for regression diagnosis.

When to expect a benefit
------------------------

SPLA helps most when:

* the model has many segments and the LM system is large enough that direct
  solves are costly;
* the residual spectrum of the normal matrix has compressible structure (a
  modest number of high-overlap directions);
* you are running ``matfree`` on a model that would otherwise stall in plain
  diagonal-preconditioned PCG.

It is *diagnostic rather than accelerative* when the cross-segment coupling is
broad-spectrum and no small block structure, positive low-rank correction, or
coarse space captures the dominant modes. In that case the diagnostics report
that the current preconditioner is not compressing the solve effectively, and a
direct solve may be preferable.

See also
--------

* :doc:`optimization` -- LM strategies and configuration.
* :doc:`/api/optimizer` -- ``SPLAMixin`` API reference.
