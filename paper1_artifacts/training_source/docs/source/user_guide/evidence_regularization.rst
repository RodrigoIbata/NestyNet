Evidence-Based Regularization
=============================

NestyNet can regularize an LM fit using a Bayesian **Laplace evidence**
criterion rather than hand-tuned penalty weights. Two families of penalties are
involved -- residual-space *patch* terms and parameter-space *segment priors*
-- and their strengths are scored automatically by the marginal likelihood.

.. note::

   "Evidence" here refers to the Bayesian Laplace marginal likelihood, not to
   observational data.

The augmented objective
-----------------------

Writing the standardized residual :math:`z(\theta) = \Sigma^{-1/2} r(\theta)`,
the inner LM step minimizes

.. math::

   \Phi(\theta) = \tfrac12 \|z\|^2
     + \tfrac12 \sum_{f} \eta_f \|\mathbf{A}_f z\|^2
     + \tfrac12 \sum_{(\ell,s)} \tilde\alpha_s^{(\ell)}
       (\theta_s^{(\ell)} - \mu_s^{(\ell)})^\top \mathbf{R}_s^{(\ell)}
       (\theta_s^{(\ell)} - \mu_s^{(\ell)}) .

The middle term is the **patch** family and the last term is the **segment
prior**. Both are quadratic, so the inner problem remains an ordinary
least-squares LM solve.

Patch terms (residual whitening)
--------------------------------

Patch terms penalize residual components that look locally like a constant
offset, a slope, or a quadratic trend on a chosen neighbourhood scale. For each
sample a :math:`k`-nearest-neighbour neighbourhood is chosen and a local
polynomial design matrix is orthogonalized (thin QR) into ``mean``, ``slope``,
and ``quad`` family blocks. The penalty is the squared projection of the local
residual onto each family. Stacking over samples yields sparse global operators
:math:`\mathbf{A}_f`, equivalently replacing the data precision by

.. math::

   \mathbf{Q} = \mathbf{I} + \sum_f \eta_f\, \mathbf{A}_f^\top \mathbf{A}_f .

These operators are built once from the sampled input geometry and held fixed
during optimization. They are backed by
:class:`nestynet.adaptors.patch_residuals.PatchResidualProvider`.

Gauge-aware segment priors
--------------------------

The segment prior is a Gaussian shrinkage toward stage-local anchors
:math:`\mu_s^{(\ell)}` taken from the canonical initialization (see
:doc:`canonical_init`). The precision template is built from stage-local family
scales, so first-stage and second-stage kernel directions get different RMS
pools rather than sharing one global ``K``-family scale. The shrinkage is
stage-local rather than fused across layers, which keeps parameters near their
canonical values without forcing cross-stage coupling. It is backed by
:class:`nestynet.adaptors.prior_adaptors.PriorResidualProvider`.

For the dual stack, the inner stage starts partly as an exact feature lift, so
its shrinkage is warmed up gradually per segment, while the outer stage is
shrunk from the outset.

Scoring strengths via Laplace evidence
--------------------------------------

Rather than tuning :math:`\eta_f` and :math:`\alpha_s^{(\ell)}` by hand, an
outer loop scores them through the Laplace approximation to the marginal
likelihood,

.. math::

   \log p(y) \approx -\tfrac12 z^\top \mathbf{Q} z
     - \tfrac12 (\theta - \mu)^\top \mathbf{P}(t)(\theta - \mu)
     + \tfrac12 \log|\mathbf{Q}|
     + \tfrac12 \log|\mathbf{P}(t)|
     - \tfrac12 \log|\mathbf{H}|,

with Gauss-Newton Hessian :math:`\mathbf{H} \approx \mathbf{J}_z^\top
\mathbf{Q} \mathbf{J}_z + \mathbf{P}(t)`. This cleanly separates roles: the
inner loop is an LM solve of the augmented objective, while the outer evidence
loop scores the regularization strengths.

Prior decay
-----------

The segment prior is most useful as an early guide into a good basin and should
then be annealed away. In the paper's ablation, a canonical-plus-decay recipe
(annealing the prior over a window late in training) was the strongest variant,
improving geometric-mean best validation MSE by factors of about
:math:`3.9`--:math:`4.2` over the plain baselines.

Configuration
-------------

Evidence regularization is configured through
:class:`nestynet.optimizer.evidence.EvidenceConfig` and the gauge bookkeeping in
:class:`nestynet.optimizer.gauge.GaugeController`. A typical pattern enables the
canonical initialization, turns on the segment prior, and schedules its decay::

   from nestynet.optimizer.evidence import EvidenceConfig

   ev = EvidenceConfig(
       enabled=True,
       segment_alpha_init=1.0,      # initial segment-prior strength
       prior_decay_start_iter=800,  # begin annealing the prior
       prior_decay_end_iter=1000,   # prior fully decayed by here
       prior_decay_final_scale=0.0,
   )

See ``EvidenceConfig`` in the API reference for the full list of switches
(patch strengths ``lambda_mean``/``lambda_slope``/``lambda_quad``, prior
scales, evidence log-determinant estimators, and activation/pruning controls).

See also
--------

* :doc:`canonical_init` -- the anchors used by the segment prior.
* :doc:`/api/optimizer` -- ``EvidenceConfig`` and ``GaugeController``.
* :doc:`/api/adaptors` -- patch and prior residual providers.
