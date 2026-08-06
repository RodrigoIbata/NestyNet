ODE Integration
===============

NestyNet can solve ordinary differential equations and initial value problems.

Overview
--------

NestyNet solves ODEs by:

1. Representing the solution as a neural network of time
2. Using analytic derivatives for time derivatives
3. Enforcing initial/boundary conditions
4. Minimizing ODE residuals

Simple Harmonic Oscillator
---------------------------

Solve :math:`\frac{d^2x}{dt^2} + \omega^2 x = 0` with :math:`x(0) = 1, \dot{x}(0) = 0`.

::

   import torch
   import nestynet
   from nestynet.default_setup import initialize_environment, dtype

   initialize_environment(42)
   device = torch.device('cpu')

   # Create model x(t)
   model = nestynet.nets.NestyNet_Model(
       'tJ_Model',  # Good for periodic solutions
       Nout_size=1,  # Single output x(t)
       Nx_size=1,    # Time as input
       num_segments=20,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   omega = 2.0  # Angular frequency

   def sho_residual(batch):
       t, _ = batch

       # Get solution and derivatives
       x = model(t)
       x_dot = model.grad(t)[:, :, 0]      # dx/dt
       x_ddot = model.grad_grad(t)[:, :, 0, 0]  # d²x/dt²

       # ODE residual: d²x/dt² + ω²x = 0
       residual = x_ddot + omega**2 * x
       return residual

   # Initial conditions as additional residuals
   def initial_conditions_residual():
       t0 = torch.zeros(1, 1, dtype=dtype, device=device)

       x0 = model(t0)
       x_dot0 = model.grad(t0)[:, :, 0]

       # x(0) = 1, dx/dt(0) = 0
       res_x = x0 - 1.0
       res_v = x_dot0 - 0.0

       return torch.cat([res_x, res_v])

   # Time points
   t = torch.linspace(0, 10, 1000, dtype=dtype, device=device).reshape(-1, 1)
   dummy = torch.zeros_like(t)

   dataset = torch.utils.data.TensorDataset(t, dummy)
   dataloader = torch.utils.data.DataLoader(dataset, batch_size=256)

   # Train
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   residuals = nestynet.optimizer.ResidualsModule(
       [adaptor], dataloader=dataloader, device=device
   )

   cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve')
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       model.parameters(), [lambda _: residuals], cfg=cfg
   )

   for epoch in range(500):
       loss = opt.step()
       if opt.state.get('halt'):
           break

   # Verify solution: x(t) = cos(ωt)
   with torch.no_grad():
       t_test = torch.linspace(0, 10, 100, dtype=dtype, device=device).reshape(-1, 1)
       x_pred = model(t_test)
       x_exact = torch.cos(omega * t_test)
       error = (x_pred - x_exact).abs().mean()
       print(f"Mean absolute error: {error:.6e}")

System of ODEs
--------------

Lotka-Volterra (Predator-Prey)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Solve the coupled system:

.. math::

   \frac{dx}{dt} &= \alpha x - \beta xy \\
   \frac{dy}{dt} &= \delta xy - \gamma y

::

   # Model for (x, y) with 2 outputs
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=2,  # (predator, prey)
       Nx_size=1,    # Time
       num_segments=30,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   # Parameters
   alpha, beta, gamma, delta = 1.0, 0.1, 1.5, 0.075

   def lotka_volterra_residual(batch):
       t, _ = batch

       # Get populations
       xy = model(t)
       x = xy[:, 0:1]  # Prey
       y = xy[:, 1:2]  # Predator

       # Get time derivatives
       xy_dot = model.grad(t)
       x_dot = xy_dot[:, 0:1, 0]
       y_dot = xy_dot[:, 1:2, 0]

       # ODE system
       residual_x = x_dot - (alpha * x - beta * x * y)
       residual_y = y_dot - (delta * x * y - gamma * y)

       return torch.cat([residual_x, residual_y], dim=1)

   # Initial conditions: x(0) = 10, y(0) = 5
   def initial_conditions():
       t0 = torch.zeros(1, 1, dtype=dtype, device=device)
       xy0 = model(t0)

       res_x = xy0[:, 0:1] - 10.0
       res_y = xy0[:, 1:2] - 5.0

       return torch.cat([res_x, res_y], dim=1)

Higher-Order ODEs
-----------------

Convert to First-Order System
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For :math:`\frac{d^3x}{dt^3} + a\frac{d^2x}{dt^2} + b\frac{dx}{dt} + cx = 0`:

Define state vector :math:`\mathbf{y} = [x, \dot{x}, \ddot{x}]^T`::

   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=3,  # (x, x_dot, x_ddot)
       Nx_size=1,    # Time
       num_segments=30,
       model_scale=0.1,
       dtype=dtype,
       device=device
   )

   def third_order_ode_residual(batch):
       t, _ = batch

       # State vector
       y = model(t)
       x = y[:, 0:1]
       x_dot = y[:, 1:2]
       x_ddot = y[:, 2:3]

       # Derivatives
       y_dot = model.grad(t)
       dx_dt = y_dot[:, 0:1, 0]
       dx_dot_dt = y_dot[:, 1:2, 0]
       dx_ddot_dt = y_dot[:, 2:3, 0]

       # Consistency constraints
       res1 = dx_dt - x_dot
       res2 = dx_dot_dt - x_ddot

       # Original ODE
       a, b, c = 1.0, 2.0, 1.0
       res3 = dx_ddot_dt + a * x_ddot + b * x_dot + c * x

       return torch.cat([res1, res2, res3], dim=1)

Stiff ODEs
----------

For stiff problems, use smaller time steps and more segments::

   # Dense sampling for stiff regions
   t_stiff = torch.linspace(0, 0.1, 500, dtype=dtype, device=device)
   t_normal = torch.linspace(0.1, 10, 500, dtype=dtype, device=device)
   t = torch.cat([t_stiff, t_normal]).reshape(-1, 1)

   # More segments
   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=1,
       Nx_size=1,
       num_segments=50,  # More capacity
       model_scale=0.05,  # Smaller initial scale
       dtype=dtype,
       device=device
   )

Boundary Value Problems
-----------------------

Two-Point BVP
~~~~~~~~~~~~~

Solve :math:`\frac{d^2x}{dt^2} = f(t, x, \dot{x})` with :math:`x(0) = a, x(T) = b`::

   def bvp_residual(batch):
       t, _ = batch

       # ODE residual (interior points)
       x = model(t)
       x_ddot = model.grad_grad(t)[:, :, 0, 0]
       f = forcing_function(t, x, model.grad(t))
       residual_ode = x_ddot - f

       return residual_ode

   def boundary_conditions():
       # Left boundary: x(0) = a
       t0 = torch.zeros(1, 1, dtype=dtype, device=device)
       x0 = model(t0)
       res_left = x0 - a

       # Right boundary: x(T) = b
       tT = torch.ones(1, 1, dtype=dtype, device=device) * T
       xT = model(tT)
       res_right = xT - b

       return torch.cat([res_left, res_right])

Using LeapfrogStepAdaptor
-------------------------

The :class:`~nestynet.adaptors.integration_adaptors.LeapfrogStepAdaptor` provides
symplectic integration for ODE problems::

   from nestynet.adaptors import LeapfrogStepAdaptor

   base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)

   leapfrog_adaptor = LeapfrogStepAdaptor(base_adaptor)

Hamiltonian Systems
-------------------

For Hamiltonian dynamics :math:`\dot{q} = \frac{\partial H}{\partial p}, \dot{p} = -\frac{\partial H}{\partial q}`::

   from nestynet.adaptors import ActionAnglesAdaptor

   # Model for (q, p)
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 1, 30, 0.1, dtype, device)

   base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)
   aa_adaptor = ActionAnglesAdaptor(base_adaptor)

Comparison with Numerical Methods
----------------------------------

Advantages of Neural ODE Approach
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Continuous solution**: Get :math:`x(t)` for any :math:`t`
* **Analytic derivatives**: Derivatives available anywhere
* **Smooth interpolation**: No discretization artifacts
* **Parameter estimation**: Can learn ODE parameters simultaneously

Example: Learning ODE Parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

   # Unknown damping coefficient
   gamma = torch.nn.Parameter(torch.tensor(0.1, dtype=dtype, device=device))

   def damped_oscillator_residual(batch):
       t, _ = batch

       x = model(t)
       x_dot = model.grad(t)[:, :, 0]
       x_ddot = model.grad_grad(t)[:, :, 0, 0]

       # ODE with unknown γ: d²x/dt² + γ dx/dt + ω²x = 0
       omega = 2.0
       residual = x_ddot + gamma * x_dot + omega**2 * x

       return residual

   # Optimize both model parameters and γ
   all_params = list(model.parameters()) + [gamma]
   opt = nestynet.optimizer.Predictive_LM_Optimizer(
       all_params, [lambda _: residuals], cfg=cfg
   )

Best Practices
--------------

1. **Choose appropriate model type**:
   - ``tJ_Model`` for periodic solutions
   - ``G_Model`` for general smooth solutions

2. **Sample time points appropriately**:
   - More points where solution varies rapidly
   - Fewer points in smooth regions

3. **Weight initial conditions**:
   - Use higher weights to enforce ICs strictly
   - Or use soft constraints with lower weights

4. **Normalize time domain**:
   - Work on [0, 1] for better numerics
   - Scale back to physical time afterward

5. **Check conservation**:
   - For Hamiltonian systems, verify energy conservation
   - For other systems, check known invariants

6. **Start simple**:
   - Begin with fewer segments
   - Add more if accuracy insufficient

7. **Validate against known solutions**:
   - Test on problems with analytic solutions first
   - Compare with traditional ODE solvers
