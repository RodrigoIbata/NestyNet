Parameter Ordering
==================

Understanding parameter ordering is crucial for working with NestyNet's internals.

Overview
--------

NestyNet uses two main parameter ordering conventions:

* **TSOP**: Type-Segment-Output-Parameter (PyTorch internal)
* **OSTP**: Output-Segment-Type-Parameter (optimizer interface)

TSOP Order
----------

This is the native PyTorch storage order used inside model classes.

Structure
~~~~~~~~~

Parameters are organized as:

1. **Type** (T): Parameter group (a, b, c, K)
2. **Segment** (S): Segment index (0 to num_segments-1)
3. **Output** (O): Output dimension (0 to Nout-1)
4. **Parameter** (P): Individual parameter within the group

Example
~~~~~~~

For a model with:

* 2 outputs (Nout=2)
* 3 segments (S=3)
* 2 input features (Nx=2)

The ``a`` parameters are stored as::

   a_fit: Tensor[Type=0, Segment=0..2, Output=0..1, Param=0]

The ``K`` parameters are stored as::

   K_fit: Tensor[Type=0, Segment=0..2, Output=0..1, Param=0..1]

OSTP Order
----------

This is the order used by adaptors when interfacing with optimizers.

Structure
~~~~~~~~~

Parameters are reorganized as:

1. **Output** (O): Output dimension (0 to Nout-1)
2. **Segment** (S): Segment index (0 to num_segments-1)
3. **Type** (T): Parameter group (a, b, c, K)
4. **Parameter** (P): Individual parameter within the group

Rationale
~~~~~~~~~

OSTP ordering provides better cache locality for:

* Output-wise separable optimization
* Segment-wise block processing
* Type-aware parameter updates

Conversion
~~~~~~~~~~

The ``SegmentedAdaptor`` automatically handles TSOP ↔ OSTP conversion::

   # Model stores in TSOP
   model = nestynet.nets.NestyNet_Model(...)

   # Adaptor exposes OSTP to optimizer
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)

Which Adaptor Uses Which Order?
--------------------------------

Different adaptors use different conventions:

+---------------------------+-------+
| Adaptor                   | Order |
+===========================+=======+
| AutogradAdaptor           | TSOP  |
+---------------------------+-------+
| SegmentedAdaptor          | OSTP  |
+---------------------------+-------+
| SequentialAdaptor         | OSTP  |
+---------------------------+-------+
| SequentialSegmentedAdaptor| OSTP  |
+---------------------------+-------+

Parameter Groups
----------------

Each segment has four parameter types:

a: Amplitude
~~~~~~~~~~~~

* Shape per segment: ``(Nout, 1)``
* Controls output scaling
* Always positive (enforced via parameterization)

b: Bias
~~~~~~~

* Shape per segment: ``(Nout, Nx)``
* Controls input shift
* Unbounded

c: Weight Normalization
~~~~~~~~~~~~~~~~~~~~~~~

* Shape per segment: ``(Nout, 1)``
* Additional scaling for weight normalization
* Only used in some model variants

K: Kernel/Weight
~~~~~~~~~~~~~~~~

* Shape per segment: ``(Nout, Nx)``
* Main weight matrix
* Can be Hermitian in some models

Total Parameters
~~~~~~~~~~~~~~~~

For a model with ``S`` segments:

.. math::

   N_{params} = S \times N_{out} \times (2 + 2 N_x)

Example: S=30, Nout=2, Nx=3:

.. math::

   N_{params} = 30 \times 2 \times (2 + 6) = 480

Working with Parameters Directly
---------------------------------

Accessing Parameters
~~~~~~~~~~~~~~~~~~~~

::

   # Get parameters in TSOP order
   params = model.get_parameters()

   # Access specific parameter group
   a_params = model.a_fit  # All 'a' parameters
   K_params = model.K_fit  # All 'K' parameters

Setting Active Segments
~~~~~~~~~~~~~~~~~~~~~~~

::

   import torch

   # Activate only first 10 segments
   model.set_active_segments(torch.arange(10))

   # Activate specific segments
   model.set_active_segments(torch.tensor([0, 2, 5, 7]))

Optimizer-Global Layout
-----------------------

When using multiple providers, parameters are concatenated in provider-major order:

.. math::

   \theta_{global} = [\text{OSTP}(provider_0) \mid \text{OSTP}(provider_1) \mid ...]

Each provider contributes its parameters in OSTP order.

Bookkeeping Maps
----------------

The optimizer maintains several index maps:

analytic_map
~~~~~~~~~~~~

Global indices that a provider's gradient rows refer to. One-to-one with the provider's parameter slice.

global_map
~~~~~~~~~~

Same indices carried unchanged through the optimizer. Used for bucket formation and merges.

dimension_map
~~~~~~~~~~~~~

Per-parameter tags:

* ``-1``: Parameter influences all outputs
* ``d``: Parameter influences only output column ``d``

This allows the optimizer to exploit separability.

Practical Implications
----------------------

For Users
~~~~~~~~~

* You typically don't need to worry about parameter ordering
* Adaptors handle conversions automatically
* Just use the high-level API

For Developers
~~~~~~~~~~~~~~

* When implementing new adaptors, be careful about parameter order
* Document which order your adaptor uses
* Use helper functions from ``nestynet.adaptors.param_order``
* Check ``nestynet/optimizer/predictive_lm/main.py:8-73`` for detailed conventions

Example: Custom Parameter Access
---------------------------------

::

   import nestynet
   import torch

   # Create model
   model = nestynet.nets.NestyNet_Model('G_Model', 2, 3, 10, 0.1, torch.float64, 'cpu')

   # Access parameters in TSOP order
   print("Model parameters (TSOP):")
   for name, param in model.named_parameters():
       print(f"  {name}: {param.shape}")

   # Create adaptor (exposes OSTP)
   adaptor = nestynet.adaptors.SegmentedAdaptor(model)

   # Adaptor automatically handles conversion
   print(f"Total parameters: {adaptor.num_parameters()}")
   print(f"Active parameters: {adaptor.num_parameters_active()}")
