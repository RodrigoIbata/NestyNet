Adaptors
========

.. automodule:: nestynet.adaptors
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: CoordinateMap, IdentityMap, SelectMap, AffineMap, RotateMap, AngleFourierMap, SafeUnitVectorMap, ConcatMap, ChainMap, LinearAffineMap, QuadraticFormMap, LogMonomialMap

Core Adaptors
-------------

SegmentedAdaptor
~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.adaptors.SegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Main adaptor for segmented models with analytic derivatives. Uses OSTP parameter ordering.

AutogradAdaptor
~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.adaptors.AutogradAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Fallback adaptor using PyTorch autograd.

Sequential Adaptors
-------------------

SequentialAdaptor
~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.sequential_adaptors.SequentialAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Chains multiple providers for multi-stage training.

Specialized Adaptors
--------------------

VarProAdaptor
~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.varpro_adaptors.VarProAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Variable Projection adaptor for separable nonlinear least squares.

LossAdaptor
~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.loss_adaptors.LossAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Decorates providers with custom loss functions.

AutoLossAdaptor
~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.loss_adaptors.AutoLossAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Automatic loss adaptor that infers the appropriate loss function.

AbsOutputAdaptor
~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.abs_output_adaptor.AbsOutputAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Wraps provider output through absolute value.

Stacking Adaptors
-----------------

SingleSegmentedAdaptor
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.stacking_adaptors.SingleSegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

DualSegmentedAdaptor
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.stacking_adaptors.DualSegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

ResNetBlockAdaptor
~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.resnet_block_adaptor.ResNetBlockAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

These adaptors combine multiple providers vertically (stacking residuals),
optionally with a ResNet-style skip connection around the inner block.

Concatenation Adaptors
----------------------

ConcatAdaptor
~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.concatenation_adaptors.ConcatAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

IdentityAdaptor
~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.concatenation_adaptors.IdentityAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Outer Function Adaptor
----------------------

.. autoclass:: nestynet.adaptors.outer_function_adaptor.OuterFunctionAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Applies an outer function to provider output.

PDE Adaptors
------------

PDESegmentedAdaptor
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_adaptors.PDESegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Base adaptor for PDE solving with collocation points and boundary conditions.

TimePDESegmentedAdaptor
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_adaptors.TimePDESegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Time-dependent PDE adaptor.

EulerLagrangePDESegmentedAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_adaptors.EulerLagrangePDESegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Euler-Lagrange PDE adaptor.

FokkerPlanck1D_SegmentedAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_adaptors.FokkerPlanck1D_SegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

1D Fokker-Planck equation adaptor.

FokkerPlanck2D_SegmentedAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_adaptors.FokkerPlanck2D_SegmentedAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

2D Fokker-Planck equation adaptor.

PDEAutogradAdaptor
~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_adaptors.PDEAutogradAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Autograd-based PDE adaptor.

PDE Boundary Conditions
-----------------------

PDESegmentedAdaptorBC
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_BCs.PDESegmentedAdaptorBC
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

PDE adaptor with boundary conditions.

PeriodicBC
~~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_BCs.PeriodicBC
   :members:
   :undoc-members:
   :show-inheritance:

NeumannBC
~~~~~~~~~

.. autoclass:: nestynet.adaptors.PDE_BCs.NeumannBC
   :members:
   :undoc-members:
   :show-inheritance:

Euler-Lagrange (Autograd)
-------------------------

.. autoclass:: nestynet.adaptors.EL_adaptor.EulerLagrangeAutogradAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Autograd-based Euler-Lagrange adaptor.

Dynamics Adaptors
-----------------

LeapfrogStepAdaptor
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.integration_adaptors.LeapfrogStepAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Symplectic leapfrog integration for ODEs.

LagrangianStepAdaptor
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.lagrangian_adaptor.LagrangianStepAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Lagrangian mechanics integration.

DynamicsSequentialAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.dynamics_adaptors.DynamicsSequentialAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

DynamicsStageSequentialAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.dynamics_adaptors.DynamicsStageSequentialAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Sequential dynamics stages.

DynamicsMultipleShootingAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.dynamics_adaptors.DynamicsMultipleShootingAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Multiple-shooting trajectory fitting with segment continuity constraints.

SymplecticShearAdaptor
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.symplectic_adaptor.SymplecticShearAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Symplectic shear map for separable Hamiltonian integration.

Hamiltonian / Action-Angle Adaptors
-----------------------------------

ActionAnglesAdaptor
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.Hamiltonian_adaptors.ActionAnglesAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Specialized for Hamiltonian action-angle dynamics.

Hamilton-Jacobi Adaptors
-------------------------

HJImplicitProvider
~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.HJ_adaptors.HJImplicitProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

HJInvariantsImplicitProvider
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.HJ_adaptors.HJInvariantsImplicitProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

PairActionsImplicitProvider
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.HJ_adaptors.PairActionsImplicitProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Hamilton-Jacobi equation solvers.

Pendulum Adaptors
-----------------

PendulumActionFinder1D
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.pendulum_adaptors.PendulumActionFinder1D
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

PendulumActionsImplicitProvider
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.pendulum_adaptors.PendulumActionsImplicitProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Pendulum Hamilton-Jacobi demonstrations.

Implicit Solve
--------------

.. autoclass:: nestynet.adaptors.implicit_solve_provider.ImplicitSolveProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Generic implicit equation solving.

Orbit Adjoint
-------------

.. autoclass:: nestynet.adaptors.orbit_adjoint.OrbitAdjointAdaptor3D
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Adjoint-method 3D orbit integration.

SINDy Adaptors
--------------

AnalyticSINDy
~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.sindy_adaptors.AnalyticSINDy
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

GatedSINDy
~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.sindy_adaptors.GatedSINDy
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Sparse Identification of Nonlinear Dynamics.

Data Transform Adaptors
-----------------------

InputTransformAdaptor
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.InputTransformAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Transforms input features.

LogTransformAdaptor
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.LogTransformAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

AsinhTransformAdaptor
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.AsinhTransformAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

IdentityTransformAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.IdentityTransformAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Target transform adaptors.

OutputLinkAdaptor
~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.OutputLinkAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

ExpLink
~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.ExpLink
   :members:
   :undoc-members:
   :show-inheritance:

Link functions for output.

NormalizedTiltAdaptor
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.NormalizedTiltAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Normalized, tilted density carrier built on a log-envelope. Pairs with the
log-envelope classes below.

DiagonalGaussianLogEnvelope
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.DiagonalGaussianLogEnvelope
   :members:
   :undoc-members:
   :show-inheritance:

IdentityLogEnvelope
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.data_transforms.IdentityLogEnvelope
   :members:
   :undoc-members:
   :show-inheritance:

Log-envelope carriers used by :class:`NormalizedTiltAdaptor`.

Coordinate Map Adaptor
----------------------

.. autoclass:: nestynet.adaptors.coordinate_adaptors.CoordinateMapAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Applies coordinate maps to inputs (uses ``nestynet.coords`` maps).

Observation Transform Adaptors
------------------------------

ObservationTransformAdaptor
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.observation_adaptors.ObservationTransformAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

LinearProjectionTransform
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.observation_adaptors.LinearProjectionTransform
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Observation-space transforms.

Residual Transform Adaptor
--------------------------

.. autoclass:: nestynet.adaptors.residuals_adaptor.ResidualTransformAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Custom residual transforms (Identity, Elementwise, CosSin, Concatenated).

Patch and Prior Residuals
-------------------------

These providers back the evidence-based regularization described in
:doc:`/user_guide/evidence_regularization`: patch residuals penalize local
polynomial structure in the residual field, and prior residuals shrink
parameters toward their canonical-initialization anchors.

PatchResidualProvider
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.patch_residuals.PatchResidualProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

PatchStencilBuilder
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.patch_residuals.PatchStencilBuilder
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

PriorResidualProvider
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.prior_adaptors.PriorResidualProvider
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Masked Provider and Selectors
-----------------------------

MaskedProviderAdaptor
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.masked_adaptor.MaskedProviderAdaptor
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__

Masks parameters, segments, or outputs.

Freezing Convenience Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: nestynet.adaptors.masked_adaptor.freeze_parameters

.. autofunction:: nestynet.adaptors.masked_adaptor.freeze_segments

.. autofunction:: nestynet.adaptors.masked_adaptor.freeze_outputs

.. autofunction:: nestynet.adaptors.masked_adaptor.freeze_types

Parameter Selectors
~~~~~~~~~~~~~~~~~~~

.. autoclass:: nestynet.adaptors.selectors.ParameterSelector
   :members:

.. autoclass:: nestynet.adaptors.selectors.IndexSelector
   :members:

.. autoclass:: nestynet.adaptors.selectors.SegmentSelector
   :members:

.. autoclass:: nestynet.adaptors.selectors.TypeSelector
   :members:

.. autoclass:: nestynet.adaptors.selectors.OutputSelector
   :members:

.. autoclass:: nestynet.adaptors.selectors.NamePatternSelector
   :members:

.. autoclass:: nestynet.adaptors.selectors.CompositeSelector
   :members:

Fine-grained parameter selection for freezing and masking.

Analytic Blocks
---------------

.. autoclass:: nestynet.adaptors.analytic_blocks.AnalyticBlock
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: nestynet.adaptors.analytic_blocks.Add
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Mul
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Stack
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Sin
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Cos
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Exp
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Log
   :members:

.. autoclass:: nestynet.adaptors.analytic_blocks.Power
   :members:

Composable analytic expression blocks.
