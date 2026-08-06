Canonical Initialization
========================

Most neural networks start from a random seed. NestyNet's segmented softplus
models also support a deterministic, seed-free **canonical initialization**
that embeds the best affine fit exactly and then grows segments one at a time
by residual-aligned projection. This produces repeatable fits, an
importance-ordered segment sequence, and low-overlap starting points that are
favorable for second-order optimization.

Motivation
----------

For physics applications, reproducibility matters: the same data should give
the same surrogate, and a fit should not depend on a lucky random seed. The
canonical construction provides exactly this. It also gives a natural ranking
of segments by importance, which helps you judge how much model complexity a
target actually requires.

The single-stage construction
------------------------------

For a single segmented model the canonical initializer:

1. Solves the best affine (linear + bias) least-squares fit and embeds it
   exactly as the first contribution.
2. Repeatedly adds a hinge whose direction is chosen by **residual-aligned
   projection** onto the current live input coordinates, followed by a linear
   amplitude solve.
3. Optionally prunes and reseeds collinear hinges to keep the segment set
   well-conditioned.

The construction operates only on the **live coordinates** -- those presented
to the current stage with non-negligible empirical variance across the
training set -- so dead or constant inputs do not receive spurious directions.

This logic is managed by a *gauge controller*
(:class:`nestynet.optimizer.gauge.GaugeController`), which applies the same
deterministic policy both at initialization and whenever dormant segments are
activated later in training. As a result, incremental segment growth shares one
reference policy with the initial fit.

Dual-stage (stacked) models
---------------------------

The single-stage recipe cannot be transplanted verbatim to a stacked surrogate
:math:`f(x) = f_1(f_0(x))`, because the target of the inner stage is not
observed. NestyNet builds a deterministic dual reference in four steps:

1. The inner stage is initialized as an exact affine lift
   :math:`x \mapsto [x, 0, \ldots, 0]`, passing the observed coordinates
   through unchanged and leaving the extra hidden channels neutral.
2. The outer stage is canonically initialized against the live hidden
   coordinates only.
3. With output residual :math:`r_y = y - f(x)` and hidden Jacobian
   :math:`\mathbf{J}_h = \partial f_1(h)/\partial h`, a hidden-space signal
   :math:`u = \mathbf{J}_h^\top \Sigma^{-1} r_y` is formed, the part linearly
   explained by the original inputs is removed, and the dominant remaining
   components become deterministic targets for the extra hidden channels.
4. The remaining inner-stage segments are fit to this enriched hidden target,
   and the outer stage is re-initialized on the enriched representation.

.. note::

   The flag ``canonical_dual_stage1_final_orthogonalize`` controls whether the
   inner (stage-1) directions are forced through a Gram-Schmidt
   orthogonalization at the end of the initial dual fit. It defaults to
   ``False`` so that orthogonalization is not forced until the enrichment pass
   has actually activated the extra hidden channels -- otherwise a fallback
   direction could be placed in a coordinate that carries no signal.

Relationship to the segment prior
---------------------------------

The canonical anchors are reused by the evidence-based regularizer as
stage-local shrinkage targets: parameters are kept near their canonical values
early on and the prior is then annealed away. See
:doc:`evidence_regularization` for how the segment prior is scheduled, and the
ablation in the paper showing that a canonical-plus-decay recipe is the
strongest variant.

See also
--------

* :doc:`incremental_training` -- progressive segment activation.
* :doc:`evidence_regularization` -- segment priors anchored on canonical values.
* :doc:`/api/optimizer` -- ``GaugeController`` API reference.
