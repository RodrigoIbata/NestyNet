.. NestyNet documentation master file

NestyNet Documentation
======================

**NestyNet** is a PyTorch-based deep learning library for scientific computing that specializes in segmented neural networks with analytic derivatives. It provides efficient optimization using the Levenberg-Marquardt algorithm and supports function fitting, solving PDEs, ODEs, and Hamiltonian dynamics.

.. image:: https://img.shields.io/badge/python-3.10+-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python Version

.. image:: https://img.shields.io/badge/license-MPL--2.0-blue.svg
   :target: https://www.mozilla.org/en-US/MPL/2.0/
   :alt: License

Key Features
------------

* **Segmented Neural Networks**: Efficient training and inference using segmented model architectures
* **Analytic Derivatives**: Built-in analytic gradients, Hessians, and Laplacians for faster optimization (10-100x faster than autograd)
* **Multiple Model Types**: Support for various specialized models (G_Model, G_Model_ZeroAtOrigin, Complex_G_Model, G_WN_Model, P_Model, P_Time_Model, T_Model, tJ_Model, PolyAutograd)
* **Density and DF Models**: Normalized radial and spherical density / distribution-function models with structural symmetry
* **Predictive Optimization**: Levenberg-Marquardt optimizer with predictive mechanisms, constraints, and an optional L-BFGS rescue
* **SPLA Preconditioner**: Segment-Native Preconditioning Linear Algebra (SPLA), with provable spectral bounds for large LM solves
* **Canonical Initialization**: Deterministic, seed-free initialization that embeds the best affine fit and grows segments by importance
* **Evidence-Based Regularization**: Bayesian Laplace-evidence scoring of patch and segment-prior regularization strengths
* **Proximal Auxiliary Losses**: Non-quadratic constraints (positivity, box, L1) added to the LM solve via variable splitting
* **Incremental Training**: Progressive model building with segment-wise training
* **Scientific Computing**: Specialized tools for PDEs, ODEs, Hamiltonian dynamics, and physics simulations
* **Coordinate Maps**: Composable coordinate transformations for input preprocessing
* **Statistical Sister Model**: turn any converged fit into its generative sister (``nestynet.stat``): coherent function draws, pushforward posteriors, one-solve error bars, and stationarity/tangent-adequacy self-checks, plus bootstrap-based estimates
* **MCP Server**: Model Context Protocol server for AI assistant integration

Quick Start
-----------

Installation::

   pip install -e .

Basic usage::

   import torch
   import nestynet
   from nestynet.default_setup import dtype, initialize_environment

   initialize_environment(42)

   # Create model
   model = nestynet.nets.NestyNet_Model('G_Model', Nout=2, Nx=3,
                                         num_segments=30, model_scale=0.1,
                                         dtype=dtype, device='cpu')

   # Data (X: inputs, Y: targets, S: per-point sigmas)
   dataloader = torch.utils.data.DataLoader(
       torch.utils.data.TensorDataset(X, Y, S),
       batch_size=X.shape[0], shuffle=False
   )

   # Wrap the model in an adaptor and a residuals module
   def residual_factory(_opt):
       adaptor = nestynet.adaptors.SegmentedAdaptor(model)
       return nestynet.optimizer.ResidualsModule(
           [adaptor], dataloader=dataloader, device='cpu'
       )

   # Configure and run the predictive LM optimizer
   cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve')
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       list(model.parameters()), [residual_factory], cfg=cfg
   )
   for epoch in range(500):
       loss = opt.step()
       if opt.state.get('halt'):
           break

   # One line more: the fit's function-space posterior (Paper II)
   from nestynet.stat import SisterModel
   sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior")

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   getting_started
   user_guide/index
   api/index
   examples/index
   development

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
