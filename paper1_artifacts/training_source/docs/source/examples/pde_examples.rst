PDE Examples
============

See :doc:`../user_guide/pde_solving` for detailed documentation.

Poisson Equation
----------------

This example is covered in the User Guide.

Heat Equation
-------------

This example is covered in the User Guide.

Wave Equation
-------------

This example is covered in the User Guide.

Available Example Scripts
-------------------------

See the ``examples/PDEs/`` directory in the repository for complete implementations:

* ``Poisson_PDE.py`` -- 1D/2D Poisson equation
* ``Poisson_PDE_DualSeg.py`` -- Poisson with dual-segmented model
* ``Poisson_2D_Gravity.py`` -- 2D gravitational Poisson equation
* ``FokkerPlanck_forecasting.py`` -- Fokker-Planck time-series forecasting
* ``Burgers1D_periodic_IC.py`` -- 1D Burgers' equation with periodic initial conditions
* ``Euler_Lagrange_simple.py`` -- Euler-Lagrange variational PDE
* ``Euler_Lagrange_AllenCahn.py`` -- Nonlinear Allen-Cahn phase-field Euler-Lagrange PDE
* ``IC_HelloWorld.py`` -- Initial condition hello world example

PINNacle Benchmark Plan
-----------------------

A case-by-case implementation roadmap for the PINNacle Table 3 benchmark lives
in ``examples/PINNacle/README.md``.

The unified benchmark runner and normalized result schema live in
``examples/PINNacle/run_benchmark.py`` and ``examples/PINNacle/RESULT_SCHEMA.md``.

The asymptotic optimizer protocol lives in
``examples/PINNacle/run_polish_protocol.py`` and
``examples/PINNacle/polish_registry.py``.

Step-4 ablation and writeup helpers live in
``examples/PINNacle/run_ablations.py``,
``examples/PINNacle/ablation_registry.py``, and
``examples/PINNacle/build_writeup_draft.py``.

Starter scripts currently available:

* ``examples/PINNacle/burgers1d.py`` -- official-fidelity classical 1D Burgers reproduction with zero Dirichlet boundaries
* ``examples/PINNacle/burgers2d.py`` -- coupled 2D vector Burgers starter with BC and IC sampling
* ``examples/PINNacle/gray_scott.py`` -- coupled Gray-Scott reaction-diffusion starter with BC and IC sampling
* ``examples/PINNacle/kuramoto_sivashinsky.py`` -- periodic 1D Kuramoto-Sivashinsky starter with a fourth-order finite-difference residual
* ``examples/PINNacle/ns2d_c.py`` -- regular-domain 2D Navier-Stokes starter with velocity-pressure outputs
* ``examples/PINNacle/ns2d_cg.py`` -- L-shaped 2D Navier-Stokes starter with geometry-safe collocation
* ``examples/PINNacle/ns2d_lt.py`` -- long-time 2D Navier-Stokes starter with late-time slice metrics
* ``examples/PINNacle/heat_inverse.py`` -- inverse heat starter with sparse observations and a learned coefficient field
* ``examples/PINNacle/poisson_inverse.py`` -- inverse Poisson starter with sparse observations and a learned coefficient field
* ``examples/PINNacle/poisson2d_c.py`` -- official-fidelity Poisson2d-C reproduction on the square-minus-four-circles domain
* ``examples/PINNacle/poisson2d_cg.py`` -- L-shaped 2D Poisson starter for geometry-heavy cases
* ``examples/PINNacle/poisson3d_cg.py`` -- 3D corner-cut-cube Poisson starter with slice diagnostics
* ``examples/PINNacle/poisson2d_ms.py`` -- multi-scale 2D Poisson starter with low- and high-frequency modes
* ``examples/PINNacle/wave1d_c.py`` -- official-fidelity 1D wave benchmark with the official two-mode analytic reference solution
* ``examples/PINNacle/wave2d_ms.py`` -- multi-scale 2D wave starter with displacement and velocity ICs
* ``examples/PINNacle/wave2d_cg.py`` -- L-shaped 2D wave starter with displacement and velocity ICs
* ``examples/PINNacle/poisson_nd.py`` -- official-fidelity high-dimensional Poisson benchmark on the unit hypercube
* ``examples/PINNacle/heat_nd.py`` -- official-fidelity high-dimensional heat benchmark on the unit ball with spherical Neumann flux
* ``examples/PINNacle/heat2d_ms.py`` -- official-fidelity multi-scale 2D heat benchmark with anisotropic diffusion and COMSOL-table evaluation
* ``examples/PINNacle/heat2d_cg.py`` -- L-shaped 2D heat starter with explicit BC and IC sampling
* ``examples/PINNacle/heat2d_lt.py`` -- long-time 2D heat starter with late-time slice metrics
* ``examples/PINNacle/heat2d_vc.py`` -- official-fidelity varying-coefficient 2D heat benchmark driven by the official coefficient field
