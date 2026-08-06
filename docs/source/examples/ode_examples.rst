ODE Examples
============

See :doc:`../user_guide/ode_integration` for detailed documentation.

Recommended Flow
----------------

For constrained dynamics and integration demos, a practical progression is:

1. ``SHO_lagrangian.py``:
   canonical, interpretable ``L(q,v)=0.5 v^2 - V(q)`` setup
2. ``plummer_el_action.py``:
   verifies Euler-Lagrange residuals and action identities on true Plummer orbits
3. ``plummer_el_lagrangian_fit.py``:
   learns ``V(r)`` while enforcing dynamics through ``LagrangianStepAdaptor``
4. ``plummer_el_lagrangian_fit_curriculum.py``:
   staged horizon training with prefix supervision and phase rollback
5. ``export_plummer_action_dataset.py``:
   exports SR-ready targets plus canonical action components/diagnostics

This gives a coherent story:
mechanics identities -> constrained learning -> staged training -> symbolic-regression dataset export.

Plummer Scripts (EL + Action)
-----------------------------

The Plummer sphere examples are designed to highlight both:

* Variational structure (Euler-Lagrange equations and canonical action forms)
* Integration quality under constrained model classes

Key scripts:

* ``plummer_el_action.py``:
  demonstrates ``S = \int L dt`` and its numerical agreement with
  ``\int p \cdot dq - \int H dt``, plus
  ``\int p \cdot dq \approx \int p_r dr + \int p_\phi d\phi``
* ``plummer_el_lagrangian_fit.py``:
  learns only the radial potential term while kinetic energy stays exact
* ``plummer_el_lagrangian_fit_curriculum.py``:
  same constrained model with multi-phase horizons (for harder rollout stability)
* ``export_plummer_action_dataset.py``:
  writes cycle-level data (``J_r``, ``T_r``, ``\Delta\phi``, ``\Omega_r``, ``\Omega_\phi``)
  plus action components (``W_cart``, ``W_r``, ``W_phi``, ``H_dt``, ``S_td``)

Quick Commands
--------------

Run the Plummer identity demo::

   python examples/ODEs/plummer_el_action.py

Run constrained fitting (single-stage)::

   python examples/ODEs/plummer_el_lagrangian_fit.py

Run constrained fitting (curriculum)::

   python examples/ODEs/plummer_el_lagrangian_fit_curriculum.py

Export SR dataset (example)::

   python examples/ODEs/export_plummer_action_dataset.py \
     --output examples/ODEs/plummer_action_dataset.npz \
     --n-orbits 2000 --max-trials 30000

Other ODE Scripts
-----------------

See the ``examples/ODEs/`` directory in the repository for complete implementations:

* ``SHO_lagrangian.py`` -- simple harmonic oscillator via Lagrangian mechanics
* ``SHO_leapfrog.py`` -- simple harmonic oscillator via leapfrog integration
* ``SHO_curriculum.py`` -- curriculum learning approach for the SHO
* ``grav_pot.py`` -- gravitational potential fitting
* ``grav.py`` -- gravitational dynamics
* ``henon_heiles_curriculum.py`` -- Henon-Heiles system with curriculum training
