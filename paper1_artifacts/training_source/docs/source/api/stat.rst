Statistical Layer (stat)
========================

The ``nestynet.stat`` package turns a converged NestyNet fit into its
generative *sister model*: the function-space posterior of the fit, built
from the converged Jacobian and Gauss--Newton curvature (no chains, no
sampling in parameter space).  It provides coherent function draws,
pushforward posteriors for derived quantities, one-curvature-solve error
bars, uncertainty eigenfunctions, and self-checks (stationarity and
tangent adequacy).  The theory and its validation against exact-posterior
and MCMC references are the subject of Paper II of the NestyNet series;
runnable examples live in ``examples/stat``.  See also the
:doc:`user guide page </user_guide/sister_model>`.

Sister Model
------------

.. automodule:: nestynet.stat.sister
   :members:
   :undoc-members:
   :show-inheritance:

Curvature
---------

.. automodule:: nestynet.stat.curvature
   :members:
   :undoc-members:
   :show-inheritance:

Evidence-Prior Recovery
-----------------------

.. automodule:: nestynet.stat.evidence_prior
   :members:
   :undoc-members:
   :show-inheritance:

Diagnostics
-----------

.. automodule:: nestynet.stat.diagnostics
   :members:
   :undoc-members:
   :show-inheritance:

Hard-to-Vary Certificate
------------------------

.. automodule:: nestynet.stat.hard_to_vary
   :members:
   :undoc-members:
   :show-inheritance:

Stationary Hessian
------------------

.. automodule:: nestynet.stat.stationary_hessian
   :members:
   :undoc-members:
   :show-inheritance:
