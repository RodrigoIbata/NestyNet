Function Fitting Examples
=========================

Basic Function Fitting
----------------------

Fit a simple 1D function::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   initialize_environment(42)
   device = torch.device('cpu')

   # Generate synthetic data
   x = torch.linspace(-5, 5, 1000, dtype=dtype, device=device).reshape(-1, 1)
   y = torch.sin(x) + 0.1 * torch.randn_like(x)

   # Create dataset
   dataset = torch.utils.data.TensorDataset(x, y)
   dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)

   # Create model
   model = nestynet.nets.NestyNet_Model('G_Model', 1, 1, 20, 0.1, dtype, device)

   # Set up training
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   residuals = nestynet.optimizer.ResidualsModule(
       [adaptor], dataloader=dataloader, device=device
   )
   cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve')
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(), [lambda _: residuals], cfg=cfg
   )

   # Train
   for epoch in range(200):
       loss = opt.step()
       if opt.state.get('halt'):
           print(f"Converged at epoch {epoch}")
           break

   # Evaluate
   with torch.no_grad():
       y_pred = model(x)
       mse = ((y_pred - y)**2).mean()
       print(f"Final MSE: {mse:.6e}")

Multi-Output Regression
-----------------------

Fit multiple outputs simultaneously::

   # Generate data: 2 outputs from 3 inputs
   x = torch.randn(1000, 3, dtype=dtype, device=device)
   y = torch.stack([
       x[:, 0] + x[:, 1]**2,
       torch.sin(x[:, 2]) + x[:, 0] * x[:, 1]
   ], dim=1)

   # Create model with 2 outputs
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 30, 0.1, dtype, device)

   # Rest is same as above...

Incremental Training
--------------------

Progressively add segments::

   # Create model with many segments
   model = nestynet.nets.NestyNet_Model('G_Model', 1, 1, 50, 0.1, dtype, device)

   # Start with 10 segments
   for num_segments in [10, 20, 30, 40, 50]:
       print(f"Training with {num_segments} segments...")

       model.set_active_segments(torch.arange(num_segments))

       adaptor = nestynet.adaptors.SegmentedAdaptor(model)
       residuals = nestynet.optimizer.ResidualsModule(
           [adaptor], dataloader=dataloader, device=device
       )
       cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve', max_iter=100)
       opt = nestynet.optimizer.Predictive_LM_Optimizer(
           model.parameters(), [lambda _: residuals], cfg=cfg
       )

       for epoch in range(100):
           loss = opt.step()
           if opt.state.get('halt'):
               break

       print(f"  Final loss: {loss:.6e}")

Variable Projection
-------------------

Use VarPro for separable problems::

   from nestynet.adaptors import VarProAdaptor

   # Base adaptor
   base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)

   # Wrap with VarPro
   varpro_adaptor = VarProAdaptor(
       base_adaptor,
       bias=True,
       lambda_reg=0.0
   )

   # Rest of training is same...

Complex-Valued Fitting
----------------------

Fit complex-valued functions using ``Complex_G_Model``. Input and output are
complex tensors; the model uses holomorphic softplus activations and
Hermitian adjoints (``J^H``) for the Gauss-Newton updates.

::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment

   initialize_environment(42)
   dtype = torch.complex128          # double-precision complex
   device = torch.device('cpu')

   # Complex training data: f(z) = z^2 + 1
   z = torch.linspace(-2, 2, 500, dtype=dtype, device=device).reshape(-1, 1)
   w = z**2 + 1.0

   dataset = torch.utils.data.TensorDataset(z, w)
   dataloader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

   # Create complex model
   model = nestynet.nets.NestyNet_Model(
       'Complex_G_Model', Nout_size=1, Nx_size=1,
       num_segments=20, model_scale=0.1, dtype=dtype, device=device
   )

   # Standard adaptor/optimizer workflow
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   residuals = nestynet.optimizer.ResidualsModule(
       [adaptor], dataloader=dataloader, device=device
   )
   cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve')
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(), [lambda _: residuals], cfg=cfg
   )

   for epoch in range(300):
       loss = opt.step()
       if opt.state.get('halt'):
           break

When loading complex targets from CSV, use columns named ``y_re`` and ``y_im``
and combine them::

   y_complex = y_re + 1j * y_im

See ``examples/fitting/fit_complex.py`` and ``examples/fitting/fit_complex_dual.py``
for complete runnable examples.

L-BFGS Escape on Multiplicative Gauge Freedom
-----------------------------------------------

When a model has the form ``f(x) = NN1(x) * NN2(x)``, the loss landscape
contains a flat direction: rescaling ``NN1 -> alpha*NN1`` and
``NN2 -> NN2/alpha`` leaves the output unchanged.  This makes ``J^T J``
rank-deficient and causes the LM trust region to collapse (lambda grows
without bound, steps shrink in all directions).

The **L-BFGS escape hatch** detects this stall (consecutive rejected steps)
and runs a short burst of L-BFGS iterations using the existing analytic
``J^T r`` gradient.  L-BFGS builds an approximate inverse Hessian from
gradient differences rather than from ``J^T J`` directly, and its line
search can take productive steps along the degenerate direction.  After
L-BFGS makes progress, control returns to LM with a reset lambda for
fast local convergence::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   initialize_environment(314)
   device = torch.device('cpu')

   # Synthetic data: y = sin(x1) * cos(x2)
   x = torch.randn(300, 2, dtype=dtype, device=device)
   y = torch.sin(x[:, 0:1]) * torch.cos(x[:, 1:2])
   loader = torch.utils.data.DataLoader(
       torch.utils.data.TensorDataset(x, y),
       batch_size=300, shuffle=False, drop_last=True,
   )

   # Multiplicative model: f(x) = NN1(x) * NN2(x)
   class MultiplicativeModel(torch.nn.Module):
       def __init__(self, m1, m2):
           super().__init__()
           self.m1, self.m2 = m1, m2
       def forward(self, x):
           return self.m1(x) * self.m2(x)

   m1 = nestynet.nets.NestyNet_Model('G_Model', 1, 2, 20, 10.0, dtype, device)
   m2 = nestynet.nets.NestyNet_Model('G_Model', 1, 2, 20, 10.0, dtype, device)
   model = MultiplicativeModel(m1, m2)
   adaptor = nestynet.adaptors.AutogradAdaptor(model)

   cfg = nestynet.optimizer.LMConfig(
       LM_strategy='direct_solve',
       max_iter=300,
       lbfgs_escape_enable=True,   # enable the escape hatch
       lbfgs_escape_gate=3,        # fire after 3 consecutive rejects
       lbfgs_escape_max_iter=50,   # up to 50 L-BFGS iterations per escape
       lbfgs_escape_max_attempts=10,
   )
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(),
       [lambda _: nestynet.optimizer.ResidualsModule(
           [adaptor], dataloader=loader, device=device)],
       cfg=cfg,
   )

   for epoch in range(300):
       opt.step()
       if opt.state.get('halt'):
           break

   print(f"Final loss: {opt.state['f_sq']:.3e}")
   print(f"L-BFGS escapes: {opt.state.get('lbfgs_escape_attempts', 0)}")

See ``examples/fitting/fit_multiplicative_gauge.py`` for a complete script
that compares training with and without the escape, showing ~250x loss
improvement on this problem.

Complete Example with Visualization
------------------------------------

::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype
   import matplotlib.pyplot as plt

   initialize_environment(42)
   device = torch.device('cpu')

   # Define target function
   def target_function(x):
       return torch.sin(2 * x) * torch.exp(-0.1 * x**2)

   # Generate training data
   n_train = 500
   x_train = torch.linspace(-5, 5, n_train, dtype=dtype, device=device).reshape(-1, 1)
   y_train = target_function(x_train) + 0.05 * torch.randn_like(x_train)

   # Generate test data
   n_test = 1000
   x_test = torch.linspace(-5, 5, n_test, dtype=dtype, device=device).reshape(-1, 1)
   y_test = target_function(x_test)

   # Create dataset and dataloader
   dataset = torch.utils.data.TensorDataset(x_train, y_train)
   dataloader = torch.utils.data.DataLoader(
       dataset, batch_size=128, shuffle=True, drop_last=True
   )

   # Create model
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=1,
       Nx_size=1,
       num_segments=25,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   # Set up optimization
   adaptor = nestynet.adaptors.SegmentedAdaptor(model, block_size_target=512)
   residuals = nestynet.optimizer.ResidualsModule(
       [adaptor], dataloader=dataloader, device=device
   )

   cfg = nestynet.optimizer.LMConfig(
       LM_strategy='direct_solve',
       max_iter=500,
       chisq_tol=1e-8,
       iter_info=50
   )

   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(),
       [lambda _: residuals],
       cfg=cfg
   )

   # Training loop
   print("Training model...")
   train_losses = []
   test_losses = []

   for epoch in range(500):
       train_loss = opt.step()
       train_losses.append(train_loss)

       # Evaluate on test set
       with torch.no_grad():
           y_pred_test = model(x_test)
           test_loss = ((y_pred_test - y_test)**2).mean().item()
           test_losses.append(test_loss)

       if opt.state.get('halt'):
           print(f"Converged at epoch {epoch}")
           break

       if epoch % 50 == 0:
           print(f"Epoch {epoch}: Train loss = {train_loss:.6e}, Test loss = {test_loss:.6e}")

   # Final evaluation
   model.eval()
   with torch.no_grad():
       y_pred = model(x_test)

   # Plot results
   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

   # Plot fit
   ax1.scatter(x_train.cpu(), y_train.cpu(), alpha=0.3, label='Training data')
   ax1.plot(x_test.cpu(), y_test.cpu(), 'k-', label='True function', linewidth=2)
   ax1.plot(x_test.cpu(), y_pred.cpu(), 'r--', label='NestyNet fit', linewidth=2)
   ax1.set_xlabel('x')
   ax1.set_ylabel('y')
   ax1.legend()
   ax1.set_title('Function Fit')
   ax1.grid(True, alpha=0.3)

   # Plot loss history
   ax2.semilogy(train_losses, label='Train loss')
   ax2.semilogy(test_losses, label='Test loss')
   ax2.set_xlabel('Epoch')
   ax2.set_ylabel('Loss')
   ax2.legend()
   ax2.set_title('Training History')
   ax2.grid(True, alpha=0.3)

   plt.tight_layout()
   plt.savefig('function_fit_result.png', dpi=150)
   plt.show()

   # Print statistics
   mse = ((y_pred - y_test)**2).mean().item()
   mae = (y_pred - y_test).abs().mean().item()
   print(f"\nFinal Statistics:")
   print(f"  MSE: {mse:.6e}")
   print(f"  MAE: {mae:.6e}")
   print(f"  Active segments: {model.active_segments.numel()}")
