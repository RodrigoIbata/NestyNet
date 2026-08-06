Getting Started
===============

This guide will help you get started with NestyNet.

Installation
------------

Prerequisites
~~~~~~~~~~~~~

NestyNet requires:

* Python ≥ 3.10
* PyTorch ≥ 2.6
* NumPy ≥ 2.2
* SciPy ≥ 1.15
* pandas ≥ 2.2
* psutil ≥ 7.0

Install from Source
~~~~~~~~~~~~~~~~~~~

Clone the repository and install in development mode::

   git clone https://github.com/your-username/nestynet.git
   cd nestynet
   pip install -e .

Development Installation
~~~~~~~~~~~~~~~~~~~~~~~~

For development with all dependencies::

   pip install -e ".[dev]"

For astronomy features::

   pip install -e ".[astro]"

For MCP server support (AI assistant integration)::

   pip install -e ".[mcp]"

First Steps
-----------

Environment Setup
~~~~~~~~~~~~~~~~~

Always initialize the environment for reproducible results::

   from nestynet.default_setup import initialize_environment, dtype
   import torch

   initialize_environment(42)  # Set random seed
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Creating Your First Model
~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a simple segmented model::

   import nestynet

   # Model parameters
   Nout = 2        # Number of outputs
   Nx = 3          # Number of input features
   segments = 30   # Number of segments

   # Create G_Model (segmented softplus network)
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=Nout,
       Nx_size=Nx,
       num_segments=segments,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

Command Line Interface
----------------------

NestyNet provides a command-line interface for quick model fitting::

   # Basic usage
   nestynet-fit data.csv --model G_Model --segments 32

   # With all options
   nestynet-fit data.csv \
       --model G_Model \
       --segments 32 \
       --batch 2000 \
       --epochs 500 \
       --strategy direct_solve \
       --seed 42 \
       --save model.pt

CLI Options
~~~~~~~~~~~

* ``--y-prefix``: Column prefix for target variables (default: "y")
* ``--model``: Model type (G_Model, G_Model_ZeroAtOrigin, Complex_G_Model, P_Model, P_Time_Model, T_Model, tJ_Model)
* ``--segments``: Number of segments
* ``--scale``: Model scale factor (default: 0.1)
* ``--batch``: Batch size
* ``--epochs``: Maximum epochs
* ``--strategy``: Optimization strategy (direct_solve, explicit, matfree)
* ``--seed``: Random seed for reproducibility
* ``--device``: Device to use (auto-detected if not specified)
* ``--train-size``: Number of training rows (default: ``N - val_size``)
* ``--val-size``: Number of validation rows (default: 20% of data)
* ``--block-size``: Parameter block size for optimization
* ``--varpro``: Use Variable Projection
* ``--save``: Save model state dict to file

Basic Training Example
----------------------

Complete example with data loading and training::

   import torch
   import nestynet
   from nestynet.default_setup import dtype, initialize_environment
   from torch.utils.data import DataLoader

   # Initialize
   initialize_environment(42)
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

   # Create synthetic data
   x_data = torch.randn(1000, 3, dtype=dtype, device=device)
   y_data = torch.randn(1000, 2, dtype=dtype, device=device)

   # Create dataset and dataloader
   dataset = torch.utils.data.TensorDataset(x_data, y_data)
   dataloader = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=True)

   # Create model
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 30, 0.1, dtype, device)

   # Create adaptor
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)

   # Create residuals module
   residuals = nestynet.optimizer.ResidualsModule(
       providers=[adaptor],
       dataloader=dataloader,
       device=device
   )

   # Configure optimizer
   cfg = nestynet.optimizer.LMConfig(
       LM_strategy='direct_solve',
       max_iter=500,
       chisq_tol=1e-8
   )

   # Create optimizer
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(),
       [lambda _: residuals],
       cfg=cfg
   )

   # Training loop
   for epoch in range(500):
       loss = opt.step()
       if opt.state.get('halt'):
           print(f"Training converged at epoch {epoch}")
           break

       if epoch % 10 == 0:
           print(f"Epoch {epoch}, Loss: {loss}")

Next Steps
----------

* Learn about :doc:`user_guide/models` - Different model types and their use cases
* Explore :doc:`user_guide/optimization` - Optimization strategies and configuration
* Understand :doc:`user_guide/canonical_init` - Deterministic, seed-free initialization
* Read about the :doc:`user_guide/spla` - Structured preconditioner for large LM solves
* Try :doc:`user_guide/evidence_regularization` - Automatic, evidence-scored regularization
* Add constraints with :doc:`user_guide/prox_aux_losses` - Positivity, box, and L1 terms
* Fit densities with :doc:`user_guide/density_models` - Radial and spherical PDF/DF models
* See :doc:`examples/index` - Complete examples for various applications
* Read the :doc:`api/index` - Full API reference
