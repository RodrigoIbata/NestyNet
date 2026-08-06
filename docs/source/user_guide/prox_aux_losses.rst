Proximal Auxiliary Losses
=========================

NestyNet's optimizer is a Gauss-Newton / Levenberg-Marquardt solver, which
expects quadratic (least-squares) objectives. **Proximal auxiliary losses** let
you add non-quadratic terms -- positivity, box bounds, L1 sparsity, and similar
constraints -- without injecting arbitrary curvature into the LM system. They
do this through observable-space variable splitting.

The split
---------

For an existing quadratic objective :math:`Q(\theta)` and an auxiliary term
:math:`R(h(\theta))` on some observable :math:`h(\theta)`, the implemented split
is

.. math::

   \min_{\theta, Z} \; Q(\theta) + R(Z)
     + \frac{\rho}{2}\, \|h(\theta) - Z + u\|_W^2 .

The LM stack only ever sees the quadratic residual

.. math::

   \sqrt{\rho}\,\sqrt{W}\,\bigl(h(\theta) - Z + u\bigr),

with :math:`Z`, :math:`u`, and :math:`\rho` held frozen during trial evaluation
and rejection handling. After an *accepted* step, each block updates the
auxiliary variable through the proximal operator of :math:`R`,

.. math::

   Z \leftarrow \operatorname{prox}_{R/\rho,\,W}\bigl(h(\theta) + u\bigr),
   \qquad
   u \leftarrow u + h(\theta) - Z \;\;(\text{ADMM mode only}),

and then advances an accepted-step cosine ramp for :math:`\rho`.

Basic usage
-----------

The main wrapper is :class:`nestynet.losses.prox_aux.ProxAuxProvider`. It wraps
an existing ``LAProvider``, reuses that provider's parameter blocks and
derivative machinery, and exposes the auxiliary term as an ordinary
``ResidualsModule``::

   from nestynet.losses import box_prediction_block, make_prox_aux_module

   aux = box_prediction_block(
       provider,
       name="bounded_prediction",
       lower=0.0,
       upper=1.0,
       mode="moreau",
       rho_start=1.0e-3,
       rho_final=1.0e1,
       ramp_start_accepted=5,
       ramp_length_accepted=50,
   )

   def aux_factory(opt):
       return make_prox_aux_module(aux, train_loader, device=device,
                                   normalization="sum")

Pass the factory to the optimizer alongside the data factory::

   opt = Predictive_LM_Optimizer(
       model.parameters(),
       [data_factory],
       aux_loss_factories=[aux_factory],
       cfg=cfg,
   )

If no auxiliary factories are supplied, the optimizer path is unchanged.

Built-in prox blocks
--------------------

* ``PositivityProx()`` -- projects onto :math:`h(\theta) \ge 0`.
* ``NonPositivityProx()`` -- projects onto :math:`h(\theta) \le 0`.
* ``BoxProx(lower=..., upper=...)`` -- clips to finite lower and/or upper bounds.
* ``L1Prox(lambda_value=...)`` -- weighted soft-thresholding with threshold
  :math:`\lambda / (\rho\, W_i)`.

Convenience constructors include ``positive_prediction_block``,
``nonpositive_prediction_block``, ``box_prediction_block``, and
``l1_observable_block``.

Moreau vs ADMM
--------------

* ``mode="moreau"`` keeps :math:`u = 0`; the block acts as a smooth
  pseudo-target layer.
* ``mode="admm"`` updates the scaled dual variable after accepted steps. This
  enforces constraints more strongly, but the augmented objective need not
  monotonically decrease the original constrained objective at every iteration.

Diagnostics
-----------

Each block records diagnostics in ``optimizer.state["prox_aux_last"]``,
including ``rho``, ``mode``, ``augmented_value``, ``profiled_value``,
``original_value``, ``primal_residual_norm``, ``dual_residual_norm``,
``aux_residual_norm``, and, for box-like constraints,
``max_violation`` / ``mean_violation`` / ``n_violated``. Rejected LM trials do
not update :math:`Z`, :math:`u`, :math:`\rho`, or the accepted-step count.

Batch keys
----------

The default ``batch_key="single"`` is intended for analytic terms, single-batch
loaders, or cached full-batch examples. For multi-batch loaders where each batch
needs its own :math:`Z/u` state, use ``batch_key="data_ptr"``,
``batch_key="fingerprint"``, or a custom callable.

See also
--------

* :doc:`optimization` -- the underlying LM solver.
* :doc:`/api/losses` -- proximal auxiliary loss API reference.
