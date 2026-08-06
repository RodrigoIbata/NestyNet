Model Types
===========

NestyNet provides several specialized model types for different applications.

G_Model: Segmented Softplus Networks
-------------------------------------

The G_Model is the main workhorse for general function approximation.

Mathematical Form
~~~~~~~~~~~~~~~~~

.. math::

   G(x) = \sum_{i=1}^{S} a_i \cdot \text{Softplus}\left(\sum_{j=1}^{N_x} K_{ij} \cdot x_j + b_i\right)

where:

* :math:`S` is the number of segments
* :math:`a_i` are amplitude parameters
* :math:`K_{ij}` are weight parameters
* :math:`b_i` are bias parameters
* :math:`\text{Softplus}(z) = \log(1 + e^z)`

Usage Example
~~~~~~~~~~~~~

::

   import nestynet
   from nestynet.default_setup import dtype

   model = nestynet.nets.NestyNet_Model(
       'G_Model',
       Nout_size=2,      # 2 outputs
       Nx_size=3,        # 3 input features
       num_segments=30,  # 30 segments
       model_scale=0.1,
       dtype=dtype,
       device='cpu'
   )

When to Use
~~~~~~~~~~~

* General function approximation
* Smooth, differentiable functions
* When analytic derivatives are important

P_Model: Gaussian Mixture Models
---------------------------------

The P_Model implements Gaussian Mixture Models for probability density estimation.

Mathematical Form
~~~~~~~~~~~~~~~~~

.. math::

   P(x) = \sum_{i=1}^{S} a_i \cdot \mathcal{N}(x; \mu_i, \Sigma_i)

where :math:`\mathcal{N}` is the multivariate Gaussian distribution.

Usage Example
~~~~~~~~~~~~~

::

   model = nestynet.nets.NestyNet_Model(
       'P_Model',
       Nout_size=1,
       Nx_size=3,
       num_segments=20,
       model_scale=0.1,
       dtype=dtype,
       device='cpu'
   )

When to Use
~~~~~~~~~~~

* Probability density estimation
* Clustering applications
* Statistical modeling

T_Model: t-distribution Mixture Models
---------------------------------------

The T_Model uses t-distributions for robust statistics.

Mathematical Form
~~~~~~~~~~~~~~~~~

Similar to P_Model but with t-distributions instead of Gaussians, providing heavier tails for robust estimation.

When to Use
~~~~~~~~~~~

* Robust statistics
* Outlier-resistant modeling
* Heavy-tailed distributions

tJ_Model: Periodic Functions
-----------------------------

The tJ_Model extends G_Model with trigonometric components for periodic functions.

Mathematical Form
~~~~~~~~~~~~~~~~~

Combines softplus activations with sine/cosine components:

.. math::

   f(x) = G(x) + \sum_i c_i \cos(\omega_i x) + s_i \sin(\omega_i x)

Usage Example
~~~~~~~~~~~~~

::

   model = nestynet.nets.NestyNet_Model(
       'tJ_Model',
       Nout_size=1,
       Nx_size=1,
       num_segments=20,
       model_scale=0.1,
       dtype=dtype,
       device='cpu'
   )

When to Use
~~~~~~~~~~~

* Periodic or quasi-periodic functions
* Time series with seasonal components
* Oscillatory dynamics (e.g., simple harmonic oscillator)

G_Model_ZeroAtOrigin: Origin-Constrained Networks
--------------------------------------------------

The G_Model_ZeroAtOrigin is a variant of G_Model constrained to pass through the origin,
i.e. :math:`f(0) = 0`.

When to Use
~~~~~~~~~~~

* Functions that must vanish at the origin
* Residual modeling where the baseline is zero
* Physics problems with zero boundary conditions at the origin

Complex_G_Model: Complex-Valued Networks
-----------------------------------------

The Complex_G_Model extends G_Model to the complex plane. All parameters
(:math:`a, b, K`) are complex-valued and the activation uses a holomorphic
extension of softplus:

.. math::

   G(z) = \sum_{i=1}^{S} a_i \cdot \text{Softplus}\!\left(\sum_{j=1}^{N_x} K_{ij}\,z_j + b_i\right)

Because the network is holomorphic, NestyNet computes input derivatives via
the Cauchy-Riemann equations and uses the Hermitian adjoint :math:`J^H`
(conjugate transpose) for the Gauss-Newton Hessian :math:`J^H J`.

Usage Example
~~~~~~~~~~~~~

::

   model = nestynet.nets.NestyNet_Model(
       'Complex_G_Model',
       Nout_size=1,
       Nx_size=1,
       num_segments=20,
       model_scale=0.1,
       dtype=torch.complex128,   # use complex128 for double precision
       device='cpu'
   )

For CSV data, store real and imaginary parts in separate columns
(``y_re``, ``y_im``) and combine: ``y = y_re + 1j * y_im``.

When to Use
~~~~~~~~~~~

* Complex-valued function approximation
* Quantum mechanics problems
* Signal processing with complex representations
* Holomorphic or meromorphic function learning

G_WN_Model: Weight-Normalized Networks
---------------------------------------

The G_WN_Model uses weight normalization to improve optimization stability
by decoupling the direction and magnitude of weight vectors.

When to Use
~~~~~~~~~~~

* When training is unstable with standard G_Model
* Problems benefiting from normalization techniques
* Large-scale models where conditioning matters

G_WNs_Model_varpro: Weight-Normalized VarPro Networks
------------------------------------------------------

The G_WNs_Model_varpro provides an alternative weight normalization scheme
with built-in support for Variable Projection (VarPro).

When to Use
~~~~~~~~~~~

* Separable nonlinear least squares problems
* When combining weight normalization with VarPro
* Problems where linear parameters can be solved analytically

P_Time_Model: Time-Dependent Gaussian Mixtures
-----------------------------------------------

The P_Time_Model extends P_Model with time-dependent parameters, allowing
the mixture components to evolve over time.

When to Use
~~~~~~~~~~~

* Time-varying density estimation
* Dynamical systems with evolving distributions
* Temporal modeling of probability densities

PolyAutograd: Polynomial Models
-------------------------------

The PolyAutograd model implements polynomial basis functions using PyTorch
autograd for gradient computation.

When to Use
~~~~~~~~~~~

* Problems with known polynomial structure
* Comparison with segmented models
* When polynomial features are sufficient

Parameter Structure
-------------------

All models use four parameter groups:

* **a**: Amplitude/scaling parameters (size: :math:`N_{out} \times 1` per segment)
* **b**: Bias parameters (size: :math:`N_{out} \times N_x` per segment)
* **c**: Additional scaling for weight normalization (size: :math:`N_{out} \times 1` per segment)
* **K**: Weight/kernel parameters (size: :math:`N_{out} \times N_x` per segment)

Total parameters per segment: :math:`N_{out} \times (2 + 2 N_x)`

Model Scale
-----------

The ``model_scale`` parameter controls the initial parameter variance:

* Small values (0.01-0.1): Conservative initialization, slower initial learning
* Medium values (0.1-0.5): Balanced initialization (recommended)
* Large values (0.5-1.0): Aggressive initialization, may help with complex functions

Example::

   # Conservative initialization
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 30, model_scale=0.05, ...)

   # Aggressive initialization
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 30, model_scale=0.5, ...)
