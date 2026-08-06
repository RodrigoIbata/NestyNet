Radial and Spherical Density Models
===================================

In addition to the general-purpose function-fitting models, NestyNet provides a
family of models for **normalized positive densities** and **distribution
functions** with built-in radial or spherical symmetry. These were developed
for the Plummer / Vlasov-Poisson examples, where the model must represent a
probability density (positive, integrating to one) and supply analytic
parameter derivatives for a collisionless-Boltzmann (CBE) residual.

When to use them
----------------

Use these models when the target is a density rather than an arbitrary
function, and especially when you want symmetry to be **structural** -- enforced
by the parameterization itself -- so that the optimizer cannot break it. Because
the symmetry is hard-wired, LM never wastes effort exploring asymmetric
configurations and the fits stay physically meaningful.

Radial mixtures
---------------

:class:`nestynet.nets.radial_mixture_base.RadialMixtureBase` is a softmax-weighted
mixture of normalized positive components with a pluggable radial profile. One
component is

.. math::

   |\det A|\; C_\eta\; \eta\!\bigl((x-b)^\top A A^\top (x-b)\bigr),

where the triangular factor :math:`A` is the same precision / Cholesky-style
object used by ``P_Model``, so full ellipsoidal correlations are retained while
the mixture remains positive and normalized.

Concrete subclasses and kernels:

* ``RadialGaussianP_Model`` -- Gaussian radial profile.
* ``EllipsoidalBump_Model`` -- compact "bump" profile with finite support.
* Radial kernels ``GaussianRadialKernel`` and ``FlatTopBumpRadialKernel`` supply
  the profile :math:`\eta` and its normalization constant.

Spherical density and DF models
-------------------------------

Two models hard-wire spherical symmetry about the origin:

``Spherical_Density_Model``
   A 3D PDF mixture over Cartesian :math:`(x, y, z)`. Each segment is centred at
   the origin and rotationally invariant, depending only on
   :math:`q_s = e^{2u_s}(x^2 + y^2 + z^2)`. Mixture weights are
   softmax-normalized, so the model is positive and integrates to one
   structurally.

``Spherical_DF_Model``
   A 6D phase-space PDF mixture with inputs ordered
   :math:`(x, y, z, v_x, v_y, v_z)`. Each segment depends only on
   :math:`r^2`, :math:`v^2`, and optionally :math:`r\!\cdot\!v`; the default
   non-streaming form uses

   .. math::

      q_s = e^{2u_s}\, r^2 + e^{2w_s}\, v^2 .

   The class deliberately exposes the reduced spherical parameters rather than a
   full 6D centre and Cholesky factor, so that LM cannot break the symmetry.

All of these accept a ``kernel`` choice of ``"gaussian"``, ``"student-t"``, or
``"bump"``.

Analytic derivatives for the CBE
--------------------------------

Like the other segmented models, these provide analytic parameter and input
derivatives. In the Plummer examples the collisionless-Boltzmann residual is
built from the analytic :math:`q_0` and :math:`\nabla_u q_0` derivatives of the
underlying mixture, **not** from Torch autograd. This is what makes the
phase-space fits efficient.

Worked examples
---------------

See the ``examples/Plummer/`` directory:

* ``fit_plummer_conditional_velocity.py`` -- fits a normalized 3D velocity
  density at the true radius (control experiment with the spatial density fixed
  to the exact Plummer density).
* ``fit_plummer_joint_density_velocity.py`` -- joint density-velocity fit.
* ``fit_plummer_spherical_vlasov_poisson.py`` -- spherical Vlasov-Poisson fit
  with a CBE balancing term.

See also
--------

* :doc:`models` -- the general-purpose model families.
* :doc:`/api/nets` -- radial and spherical model API reference.
