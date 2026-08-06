Optimization
============

NestyNet uses the Predictive Levenberg-Marquardt optimizer for efficient nonlinear least squares optimization.

Configuration
-------------

The optimizer is configured via the ``LMConfig`` class::

   from nestynet.optimizer import LMConfig

   cfg = LMConfig(
       LM_strategy='direct_solve',  # Linear solver strategy
       max_iter=1000,                # Maximum iterations
       chisq_tol=1e-8,              # Convergence tolerance
       lam0=1e2,                    # Initial damping
       lam_decrease_factor=3.0,     # Damping decrease factor
       lam_increase_factor=5.0      # Damping increase factor
   )

Linear Solver Strategies
-------------------------

The ``LM_strategy`` parameter controls how the normal equations are solved:

direct_solve
~~~~~~~~~~~~

Direct Cholesky factorization of the normal equations.

* **Pros**: Exact solution, reliable
* **Cons**: Memory intensive for large problems
* **Use when**: Problem size is manageable (< 10,000 parameters)

Example::

   cfg = LMConfig(LM_strategy='direct_solve')

explicit
~~~~~~~~

Form explicit Jacobian-transpose-Jacobian matrix.

* **Pros**: Can use specialized solvers
* **Cons**: Memory intensive
* **Use when**: Need explicit matrix for analysis

Example::

   cfg = LMConfig(LM_strategy='explicit')

matfree
~~~~~~~

Matrix-free conjugate gradient solver.

* **Pros**: Low memory, scalable
* **Cons**: Iterative, approximate solution
* **Use when**: Large problems (> 10,000 parameters)

Example::

   cfg = LMConfig(LM_strategy='matfree')

Damping Schemes
---------------

Marquardt Damping (Default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Marquardt scheme adjusts damping based on the gain ratio:

.. math::

   \rho = \frac{\text{actual reduction}}{\text{predicted reduction}}

* If :math:`\rho > 0.75`: Accept step, decrease :math:`\lambda` by factor of 3
* If :math:`0.25 < \rho < 0.75`: Accept step, keep :math:`\lambda`
* If :math:`\rho < 0.25`: Reject step, increase :math:`\lambda` by factor of 5

Configuration::

   cfg = LMConfig(
       lambda_scheme='marquardt',
       use_rho_with_marquardt=True,
       lam_decrease_factor=3.0,
       lam_increase_factor=5.0
   )

Dennis-Moré Damping
~~~~~~~~~~~~~~~~~~~

Alternative damping scheme::

   cfg = LMConfig(
       lambda_scheme='dennis_more',
       rho_hi=0.75,
       rho_lo=0.25
   )

Convergence Criteria
--------------------

The optimizer checks for convergence based on:

1. **Chi-square tolerance**: :math:`\chi^2 < \text{chisq\_tol}`
2. **Maximum iterations**: Iteration count exceeds ``max_iter``
3. **Damping limits**: :math:`\lambda` reaches ``lam_max``

Example::

   cfg = LMConfig(
       chisq_tol=1e-8,      # Stop when loss < 1e-8
       max_iter=1000,       # Maximum 1000 iterations
       lam_max=1e12         # Maximum damping
   )

Block-based Optimization
------------------------

For large models, use block-based parameter updates::

   adaptor = nestynet.adaptors.SegmentedAdaptor(
       model,
       block_size_target=1024  # Target 1024 parameters per block
   )

This reduces memory usage and can improve convergence.

Advanced Features
-----------------

SPLA Preconditioner
~~~~~~~~~~~~~~~~~~~

Sparse Low-rank Augmented preconditioner for large problems::

   cfg = LMConfig(
       spla_enable=True,
       spla_mode='woodbury',
       spla_rank=48,
       spla_eta=0.90
   )

Variable Projection
~~~~~~~~~~~~~~~~~~~

For separable nonlinear least squares::

   from nestynet.adaptors import VarProAdaptor

   base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   varpro_adaptor = VarProAdaptor(base_adaptor, bias=True)

Monitoring Progress
-------------------

The optimizer provides progress information::

   cfg = LMConfig(iter_info=10)  # Print every 10 iterations

   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(),
       [residuals],
       cfg=cfg
   )

   for epoch in range(max_epochs):
       loss = opt.step()

       # Check optimizer state
       if opt.state.get('halt'):
           print(f"Converged: {opt.state.get('halt_reason')}")
           break

       if epoch % 10 == 0:
           print(f"Epoch {epoch}, Loss: {loss:.6e}, λ: {opt.state.get('lam', 0):.2e}")

State Information
~~~~~~~~~~~~~~~~~

The ``opt.state`` dictionary contains:

* ``'halt'``: Boolean indicating convergence
* ``'halt_reason'``: String describing why optimization stopped
* ``'lam'``: Current damping parameter
* ``'rho'``: Current gain ratio
* ``'iter'``: Current iteration number

Best Practices
--------------

1. **Start with direct_solve**: Use this for initial experiments
2. **Tune damping**: Adjust ``lam0`` based on problem scale
3. **Use blocks for large models**: Set ``block_size_target`` appropriately
4. **Monitor convergence**: Check ``opt.state`` regularly
5. **Use analytic derivatives**: Much faster than autograd
6. **Consider incremental training**: Add segments progressively for complex problems
