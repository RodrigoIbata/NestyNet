Examples
========

This section contains complete examples demonstrating NestyNet's capabilities.

.. toctree::
   :maxdepth: 1

   function_fitting
   pde_examples
   ode_examples
   modularity_examples
   stat_examples
   no_y_examples
   utils_examples

Gallery
-------

The examples are organized by application area:

Function Fitting
~~~~~~~~~~~~~~~~

* Basic function approximation
* Multi-output regression
* Incremental training example
* Variable projection example
* Constrained fitting
* Complex-valued fitting
* Image fitting

PDE Examples
~~~~~~~~~~~~

* Poisson equation (1D, 2D, dual-segmented)
* Fokker-Planck forecasting
* Burgers' equation with periodic ICs
* Euler-Lagrange variational PDEs (electrostatics and nonlinear Allen-Cahn)
* PINNacle benchmark implementation roadmap (``examples/PINNacle/README.md``)

ODE Examples
~~~~~~~~~~~~

* Simple harmonic oscillator (Lagrangian, leapfrog, curriculum)
* Gravitational dynamics and potential fitting
* Plummer-sphere variational mechanics (``Euler-Lagrange``, ``\int p\,dq``, action identities)
* EL-constrained potential learning with staged curriculum training
* Symbolic-regression dataset export with canonical action components
* Henon-Heiles system

Modularity Examples
~~~~~~~~~~~~~~~~~~~

* Input/output wrappers over a shared segmented provider
* Observation-model swaps without changing the latent model
* Periodic residual geometry for wrapped-angle targets
* Residual ladders with explicit bypasses (stack + concat composition)
* Physical autoencoder for a two-level Boltzmann system
* SHO action-angle residual autoencoder with segmented corrections

Hamiltonian Examples
~~~~~~~~~~~~~~~~~~~~

* Action-angle variable computation (``examples/Hamiltonian/ActionAngles.py``)
* Pendulum Hamilton-Jacobi from data (``examples/Hamiltonian/Pendulum_HJ_from_data.py``)
* SHO complex generating function (``examples/Hamiltonian/SHO_Complex_GeneratingFunction.py``)

Field Animation Examples
~~~~~~~~~~~~~~~~~~~~~~~~

* Field animations and visualizations (``examples/fields/field_animations.py``)

Canonical Initialization
~~~~~~~~~~~~~~~~~~~~~~~~

* Canonical initialization demo (``examples/canonical_init/canonical_init_demo.py``)

Loss Criteria Examples
~~~~~~~~~~~~~~~~~~~~~~

* Gaussian log-likelihood (``examples/loss_criteria/Gaussian_loglike_LM.py``)
* Cross-entropy classification (``examples/loss_criteria/CrossEntropy_LM.py``)

Derivative Examples
~~~~~~~~~~~~~~~~~~~

* Evaluating analytic derivatives (``examples/derivatives/evaluate_derivatives.py``)
* Building Adam vs NestyNet benchmark metrics for function/derivative/integral quality
  (``examples/derivatives/build_adam_nestynet_paper_metrics.py``)
* Producing 2x2 paper scatter plots in relative, fractional, or absolute-error mode
  (``examples/derivatives/plot_adam_nestynet_scatter_2x2.py``)

Utility Integral Examples
~~~~~~~~~~~~~~~~~~~~~~~~~

* Complex line-integral checks in the complex plane
* Cauchy integral formula and derivative formulas
* Winding-number and multi-residue contour checks
* Contour deformation with singularity crossing behavior
* Area from contour integrals via Green's theorem

Running Examples
----------------

All examples are located in the ``examples/`` directory::

   # Function fitting
   python examples/fitting/fit_simple.py

   # PDE solving
   python examples/PDEs/FokkerPlanck_forecasting.py
   python examples/PDEs/Euler_Lagrange_AllenCahn.py

   # ODE integration (canonical Lagrangian demo)
   python examples/ODEs/SHO_lagrangian.py

   # ODE integration (minimal leapfrog adaptor demo)
   python examples/ODEs/SHO_leapfrog.py

   # Plummer variational/action identity demo
   python examples/ODEs/plummer_el_action.py

   # Plummer EL-constrained fit
   python examples/ODEs/plummer_el_lagrangian_fit.py

   # Plummer EL-constrained fit (curriculum)
   python examples/ODEs/plummer_el_lagrangian_fit_curriculum.py

   # Plummer SR dataset export
   python examples/ODEs/export_plummer_action_dataset.py --output /tmp/plummer_action_dataset.npz

   # Hamiltonian dynamics
   python examples/Hamiltonian/ActionAngles.py

   # Loss criteria
   python examples/loss_criteria/CrossEntropy_LM.py

   # Utility contour-integral demos
   python examples/utils/complex_line_integral_demo.py
   python examples/utils/cauchy_integral_formula_demo.py

   # Modularity demos (adaptor composition)
   python examples/modularity/01_input_output_wrappers.py
   python examples/modularity/02_observation_model_swap.py
   python examples/modularity/03_periodic_residual_geometry.py
   python examples/modularity/04_residual_ladder.py
   python examples/modularity/05_boltzmann_autoencoder.py
   python examples/modularity/06_sho_action_angle_autoencoder.py

   # Derivative/integral benchmark + plotting
   python examples/derivatives/build_adam_nestynet_paper_metrics.py
   python examples/derivatives/plot_adam_nestynet_scatter_2x2.py --metric error

Code Structure
--------------

Each example follows this structure::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   # 1. Initialize environment
   initialize_environment(42)
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

   # 2. Create/load data
   x_data, y_data = ...

   # 3. Create model
   model = nestynet.nets.NestyNet_Model(...)

   # 4. Set up adaptor and optimizer
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   cfg = nestynet.optimizer.LMConfig(...)
   opt = nestynet.optimizer.Predictive_LM_Optimizer(...)

   # 5. Training loop
   for epoch in range(max_epochs):
       loss = opt.step()
       if opt.state.get('halt'):
           break

   # 6. Evaluation and visualization
   ...
