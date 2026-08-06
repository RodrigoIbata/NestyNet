Optimizer
=========

.. automodule:: nestynet.optimizer
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: Predictive_LM_Optimizer

Predictive Levenberg-Marquardt
-------------------------------

.. autoclass:: nestynet.optimizer.predictive_lm.Predictive_LM_Optimizer
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Advanced Levenberg-Marquardt optimizer with predictive capabilities, analytic Jacobian computation, and adaptive damping.

Configuration
-------------

.. autoclass:: nestynet.optimizer.config.LMConfig
   :members:
   :undoc-members:
   :show-inheritance:

Configuration dataclass for optimization settings. Key parameters include:

* ``LM_strategy``: Strategy for solving linear systems ('direct_solve', 'explicit', 'matfree')
* ``lam0``: Initial damping parameter (default: 1e2)
* ``lam_decrease_factor``: Factor for decreasing damping (default: 3.0)
* ``lam_increase_factor``: Factor for increasing damping (default: 5.0)
* ``max_iter``: Maximum iterations (default: 1,000,000)
* ``chisq_tol``: Convergence tolerance (default: 1e-8)

Evidence-Based Regularization
-----------------------------

Configuration and gauge bookkeeping for the Laplace-evidence regularization
and canonical-initialization machinery. See
:doc:`/user_guide/evidence_regularization` and
:doc:`/user_guide/canonical_init` for the concepts.

EvidenceConfig
~~~~~~~~~~~~~~

.. autoclass:: nestynet.optimizer.evidence.EvidenceConfig
   :members:
   :undoc-members:
   :show-inheritance:

GaugeController
~~~~~~~~~~~~~~~

.. autoclass:: nestynet.optimizer.gauge.GaugeController
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Residuals Module
----------------

.. autoclass:: nestynet.optimizer.gauss_newton_ops.ResidualsModule
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Handles residual computation over dataloaders.

PhysOptimizer
-------------

.. autoclass:: nestynet.optimizer.phys_optimizer.PhysOptimizer
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Physics-specific optimizer with block strategies.

Utility Functions
-----------------

.. autofunction:: nestynet.optimizer.gauss_newton_ops.compute_total_loss

.. autodata:: nestynet.optimizer.registry.provider_offset

Uncertainty Quantification
--------------------------

.. automodule:: nestynet.optimizer.uncertainty
   :members:
   :undoc-members:
   :show-inheritance:

Bootstrap-based uncertainty quantification (``make_bootstrap_dataloader``, ``bootstrap_fit``).

Logging Utilities
-----------------

.. automodule:: nestynet.optimizer.logging_utils
   :members:
   :undoc-members:
   :show-inheritance:

Parameter Packing
-----------------

.. automodule:: nestynet.optimizer.param_packs
   :members:
   :undoc-members:
   :show-inheritance:

Parameter packing and registry (``ParamPack``, ``ParamRegistry``).

Constraints
-----------

.. automodule:: nestynet.optimizer.predictive_lm.constraints
   :members:
   :undoc-members:
   :show-inheritance:

Box constraints, linear equality/inequality constraints.

Diagnostics
-----------

.. automodule:: nestynet.optimizer.predictive_lm.diagnostics
   :members:
   :undoc-members:
   :show-inheritance:

SPLA Preconditioner
-------------------

Segment-Native Preconditioning Linear Algebra (SPLA) for the PCG solves. The
optimizer mixes this in to exploit the segment-diagonal-plus-overlap structure
of the Gauss-Newton matrix. See :doc:`/user_guide/spla` for the theory.

.. autoclass:: nestynet.optimizer.predictive_lm.spla.SPLAMixin
   :members:
   :undoc-members:
   :show-inheritance:

Reporting, separability summary, and condition estimation.
