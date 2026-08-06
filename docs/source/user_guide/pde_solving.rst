PDE Solving
===========

NestyNet can solve partial differential equations using physics-informed neural networks.

Overview
--------

NestyNet solves PDEs by:

1. Representing the solution as a neural network
2. Using analytic derivatives to compute PDE residuals
3. Minimizing residuals via Levenberg-Marquardt optimization

Key advantages:

* **Analytic Derivatives**: No autograd needed for spatial derivatives
* **Efficient Optimization**: LM converges faster than gradient descent
* **Flexible Boundaries**: Easy to incorporate boundary conditions

Basic PDE Solving
-----------------

Poisson Equation
~~~~~~~~~~~~~~~~

Solve :math:`\nabla^2 u = f(x, y)` on :math:`[0,1]^2` with :math:`u=0` on boundary.

::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   initialize_environment(42)
   device = torch.device('cpu')

   # Create model for solution u(x,y)
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=1,  # Single output (u)
       Nx_size=2,    # 2D domain (x, y)
       num_segments=50,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   # Define source term
   def source_term(x):
       """Right-hand side f(x,y) = -2π² sin(πx) sin(πy)"""
       return -2 * torch.pi**2 * torch.sin(torch.pi * x[:, 0:1]) * \
              torch.sin(torch.pi * x[:, 1:2])

   # Create residual function
   def poisson_residual(batch):
       x, _ = batch  # Ignore target (unsupervised)

       # Compute Laplacian using analytic derivatives
       u = model(x)
       u_xx = model.grad_grad(x)[:, :, 0, 0]  # ∂²u/∂x²
       u_yy = model.grad_grad(x)[:, :, 1, 1]  # ∂²u/∂y²
       laplacian = u_xx + u_yy

       # PDE residual: ∇²u - f(x,y)
       f = source_term(x)
       residual = laplacian - f

       return residual

   # Create collocation points
   n_points = 1000
   x = torch.rand(n_points, 2, dtype=dtype, device=device)  # Interior points
   dummy_targets = torch.zeros(n_points, 1, dtype=dtype, device=device)

   # Add boundary points (u = 0 on boundary)
   n_boundary = 100
   boundary_x = torch.zeros(4 * n_boundary, 2, dtype=dtype, device=device)
   # ... (create boundary points on all 4 edges)

   # Create dataset
   dataset = torch.utils.data.TensorDataset(x, dummy_targets)
   dataloader = torch.utils.data.DataLoader(dataset, batch_size=256)

   # Set up optimization
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   residuals = nestynet.optimizer.ResidualsModule(
       [adaptor], dataloader=dataloader, device=device
   )

   cfg = nestynet.optimizer.LMConfig(LM_strategy='matfree', max_iter=500)
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(), [lambda _: residuals], cfg=cfg
   )

   # Solve
   for epoch in range(500):
       loss = opt.step()
       if opt.state.get('halt'):
           print(f"Converged at epoch {epoch}")
           break

Using PDESegmentedAdaptor
-------------------------

The :class:`~nestynet.adaptors.PDE_adaptors.PDESegmentedAdaptor` provides
specialized functionality for PDEs::

   from nestynet.adaptors import PDESegmentedAdaptor

   # Base model
   base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)

   # Wrap in PDE adaptor
   pde_adaptor = PDESegmentedAdaptor(
       base_adaptor,
       n_collocation=4096,  # Interior collocation points
       n_bc=64,             # Boundary points
       pde_weight=1.0,      # Weight PDE residuals
       bc_weight=10.0       # Weight boundary conditions higher
   )

Boundary Conditions
-------------------

Dirichlet Boundaries
~~~~~~~~~~~~~~~~~~~~

Enforce :math:`u = g(x)` on boundary::

   def dirichlet_residual(x_boundary):
       """u(x) - g(x) = 0 on boundary"""
       u = model(x_boundary)
       g = prescribed_values(x_boundary)
       return u - g

Neumann Boundaries
~~~~~~~~~~~~~~~~~~

Enforce :math:`\frac{\partial u}{\partial n} = h(x)` on boundary::

   def neumann_residual(x_boundary, normals):
       """∂u/∂n - h(x) = 0 on boundary"""
       u_grad = model.grad(x_boundary)  # ∇u
       u_n = (u_grad * normals).sum(dim=-1, keepdim=True)  # ∂u/∂n
       h = prescribed_flux(x_boundary)
       return u_n - h

Mixed Boundaries
~~~~~~~~~~~~~~~~

Different conditions on different boundaries::

   def mixed_boundary_residual(batch):
       x, boundary_type = batch

       # Dirichlet on left/right
       mask_dirichlet = (boundary_type == 0)
       if mask_dirichlet.any():
           res_d = dirichlet_residual(x[mask_dirichlet])

       # Neumann on top/bottom
       mask_neumann = (boundary_type == 1)
       if mask_neumann.any():
           res_n = neumann_residual(x[mask_neumann])

       # Combine
       residual = torch.cat([res_d, res_n])
       return residual

Time-Dependent PDEs
-------------------

Heat Equation
~~~~~~~~~~~~~

Solve :math:`\frac{\partial u}{\partial t} = \alpha \nabla^2 u`::

   # Model u(x, y, t)
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=1,  # u
       Nx_size=3,    # (x, y, t)
       num_segments=50,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   def heat_equation_residual(batch):
       x, _ = batch  # x contains (x, y, t)

       # Time derivative
       u_t = model.grad(x)[:, :, 2:3]  # ∂u/∂t

       # Spatial Laplacian
       u_xx = model.grad_grad(x)[:, :, 0, 0]
       u_yy = model.grad_grad(x)[:, :, 1, 1]
       laplacian = u_xx + u_yy

       # Heat equation: ∂u/∂t - α∇²u = 0
       alpha = 0.01
       residual = u_t - alpha * laplacian

       return residual

   # Add initial condition: u(x, y, 0) = f(x, y)
   def initial_condition_residual(x_initial):
       """u(x, y, t=0) - f(x, y) = 0"""
       u = model(x_initial)
       f = initial_profile(x_initial[:, :2])
       return u - f

Wave Equation
~~~~~~~~~~~~~

Solve :math:`\frac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u`::

   def wave_equation_residual(batch):
       x, _ = batch

       # Second time derivative
       u_tt = model.grad_grad(x)[:, :, 2, 2]  # ∂²u/∂t²

       # Spatial Laplacian
       u_xx = model.grad_grad(x)[:, :, 0, 0]
       u_yy = model.grad_grad(x)[:, :, 1, 1]
       laplacian = u_xx + u_yy

       # Wave equation: ∂²u/∂t² - c²∇²u = 0
       c = 1.0  # Wave speed
       residual = u_tt - c**2 * laplacian

       return residual

System of PDEs
--------------

Solve coupled PDEs by using multiple outputs::

   # Model for (u, v) with 2 outputs
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=2,  # u and v
       Nx_size=2,    # (x, y)
       num_segments=50,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   def coupled_system_residual(batch):
       x, _ = batch

       # Get both solutions
       uv = model(x)
       u = uv[:, 0:1]
       v = uv[:, 1:2]

       # Get derivatives
       grad = model.grad(x)
       u_x = grad[:, 0:1, 0]
       v_y = grad[:, 1:2, 1]

       # Coupled equations
       residual_1 = u_x + v_y  # ∂u/∂x + ∂v/∂y = 0
       residual_2 = u - v      # u - v = 0

       # Stack residuals
       residual = torch.cat([residual_1, residual_2], dim=1)
       return residual

Advanced Techniques
-------------------

Adaptive Sampling
~~~~~~~~~~~~~~~~~

Sample more points where residuals are large::

   def adaptive_sample(model, n_new_points):
       """Add collocation points where error is high."""
       # Evaluate residuals on candidate points
       x_candidates = torch.rand(10000, 2, dtype=dtype, device=device)

       with torch.no_grad():
           residuals = poisson_residual((x_candidates, None))
           errors = residuals.abs()

       # Select points with highest errors
       _, indices = torch.topk(errors.squeeze(), n_new_points)
       x_new = x_candidates[indices]

       return x_new

Multi-Scale Features
~~~~~~~~~~~~~~~~~~~~

Use different segment counts for different scales::

   # Fine features with many segments
   model_fine = nestynet.nets.NestyNet_Model('G_Model', 1, 2, 100, 0.05, dtype, device)

   # Coarse features with few segments
   model_coarse = nestynet.nets.NestyNet_Model('G_Model', 1, 2, 10, 0.1, dtype, device)

   # Combine using SequentialAdaptor
   from nestynet.adaptors import SequentialAdaptor
   combined = SequentialAdaptor([
       nestynet.adaptors.SegmentedAdaptor(model_coarse),
       nestynet.adaptors.SegmentedAdaptor(model_fine)
   ])

Best Practices
--------------

1. **Use enough collocation points**: Typically 10-100× more than parameters
2. **Weight boundary conditions**: Use higher weights for hard constraints
3. **Normalize domain**: Work on [0,1]ⁿ for better numerics
4. **Start with direct_solve**: Switch to matfree for large problems
5. **Check derivatives**: Verify analytic derivatives match finite differences
6. **Monitor residuals**: Track both PDE and boundary residuals separately
7. **Use incremental training**: Start with fewer segments, add more if needed
