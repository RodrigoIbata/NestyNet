Neural Network Models
=====================

.. automodule:: nestynet.nets
   :members:
   :undoc-members:
   :show-inheritance:

Base Model
----------

.. autoclass:: nestynet.nets.base.Segmented_Base_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Model Types
-----------

G_Model
~~~~~~~

.. autoclass:: nestynet.nets.g_model.G_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

The G_Model implements segmented softplus networks with the form:

.. math::

   G(x) = \sum_i a_i \cdot \text{Softplus}(\sum_j K_{ij} \cdot x_j + b_i)

P_Model
~~~~~~~

.. autoclass:: nestynet.nets.p_model.P_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Gaussian Mixture Model for probability density estimation.

T_Model
~~~~~~~

.. autoclass:: nestynet.nets.t_model.T_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

t-distribution Mixture Model for robust statistics.

tJ_Model
~~~~~~~~

.. autoclass:: nestynet.nets.tj_model.tJ_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Periodic function model with trigonometric components.

G_Model_ZeroAtOrigin
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.g_model.G_Model_ZeroAtOrigin
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

G_Model variant constrained to pass through the origin.

Complex_G_Model
~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.complex_g_model.Complex_G_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Complex-valued G_Model for complex-domain problems.

G_WN_Model
~~~~~~~~~~~

.. autoclass:: nestynet.nets.g_wn_model.G_WN_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Weight-normalized variant of G_Model.

G_WNs_Model_varpro
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.g_wns_model_varpro.G_WNs_Model_varpro
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Alternative weight normalization with VarPro support.

P_Time_Model
~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.p_time_model.P_Time_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Time-dependent Gaussian Mixture Model.

PolyAutograd
~~~~~~~~~~~~

.. autoclass:: nestynet.nets.PolyAutograd.PolyAutograd
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Polynomial model using autograd.

Radial and Spherical Density Models
-----------------------------------

Models for radial mixtures and spherically symmetric densities and
distribution functions, used for the Plummer / Vlasov-Poisson examples. See
:doc:`/user_guide/density_models` for usage.

RadialMixtureBase
~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.radial_mixture_base.RadialMixtureBase
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

RadialGaussianP_Model
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.radial_mixture_base.RadialGaussianP_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

EllipsoidalBump_Model
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.radial_mixture_base.EllipsoidalBump_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Spherical_Density_Model
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.spherical_density_model.Spherical_Density_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Spherical_DF_Model
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.spherical_df_model.Spherical_DF_Model
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Radial Kernels
~~~~~~~~~~~~~~~

.. autoclass:: nestynet.nets.radial_mixture_base.GaussianRadialKernel
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: nestynet.nets.radial_mixture_base.FlatTopBumpRadialKernel
   :members:
   :undoc-members:
   :show-inheritance:

Model Factory
-------------

.. autofunction:: nestynet.nets.nestynet.NestyNet_Model
