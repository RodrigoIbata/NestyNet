# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# optimizer/__init__.py
# Coordinate / feature maps (re-exported here for convenience)
from nestynet.coords import (
    AffineMap,
    AngleFourierMap,
    ChainMap,
    ConcatMap,
    CoordinateMap,
    IdentityMap,
    LinearAffineMap,
    LogMonomialMap,
    QuadraticFormMap,
    RotateMap,
    SafeUnitVectorMap,
    SelectMap,
)

from ._protocols import (
    SPLAAtomicHingeProvider,
    SPLACacheSemanticsProvider,
    SPLADiagJTJProvider,
    SPLADirectPriorCurvatureProvider,
    SPLANormalMatmatProvider,
    SPLAParameterBlockProvider,
    SPLAResidualProductProvider,
    SPLASelectedNormalProvider,
    SPLASolverBlockProvider,
)
from .abs_output_adaptor import AbsOutputAdaptor
from .adaptor_utils import get_detailed_dims
from .adaptors import AutogradAdaptor, LAProvider, SegmentedAdaptor, VectorizedAutogradAdaptor
from .concatenation_adaptors import ConcatAdaptor, IdentityAdaptor
from .coordinate_adaptors import CoordinateMapAdaptor
from .data_transforms import (
    AsinhTransformAdaptor,
    DiagonalGaussianLogEnvelope,
    ExpLink,
    IdentityLogEnvelope,
    IdentityTransformAdaptor,
    InputTransformAdaptor,
    LogTransformAdaptor,
    NormalizedTiltAdaptor,
    OutputLinkAdaptor,
    SigmoidLink,
)
from .dynamics_adaptors import (
    DynamicsMultipleShootingAdaptor,
    DynamicsSequentialAdaptor,
    DynamicsStageSequentialAdaptor,
)
from .EL_adaptor import EulerLagrangeAutogradAdaptor
from .likelihoods import (
    BinomialFamily,
    CensoredGaussianFamily,
    GaussianFamily,
    LikelihoodFamily,
    PoissonFamily,
)
from .observation_adaptors import (
    LinearProjectionTransform,
    ObservationTransform,
    ObservationTransformAdaptor,
)
from .observation_ambiguity import (
    ambiguity_modes,
    ambiguity_report,
    effective_dimension,
    latent_envelope,
    observed_information,
)
from .observation_growth import (
    adjoint_canonical_growth,
    rank_segments_by_observed_gain,
    segment_observability,
    window_invisible_segments,
    windowed_affine_seed,
)
from .observation_model import ObservationModelProvider
from .observation_varpro import WindowedVarProProvider
from .patch_residuals import PatchResidualProvider, PatchStencilBuilder
from .response_operators import (
    ComposedResponse,
    DenseResponse,
    FFTConvolutionResponse,
    IdentityResponse,
    ResponseOperator,
    SparseRowOperator,
    binning_response,
    convolution_response,
    mask_response,
)

try:
    from .Hamiltonian_adaptors import (
        ActionAngleResidualTransform,
        ActionAnglesAdaptor,
        ActionAnglesImplicitProvider,
    )
except ModuleNotFoundError:
    ActionAngleResidualTransform = None
    ActionAnglesAdaptor = None
    ActionAnglesImplicitProvider = None

try:
    from .HJ_adaptors import (
        AngleLinearityImplicitProvider,
        HJImplicitProvider,
        HJInvariantsImplicitProvider,
        HJLearnableH0Provider,
        IsochroneLearnableH0,
        LearnableH0Module,
        PairActionsImplicitProvider,
        create_hj_training_factories,
        create_hj_training_system,
        create_learnable_h0_training_factories,
    )
except ModuleNotFoundError:
    AngleLinearityImplicitProvider = None
    HJImplicitProvider = None
    HJInvariantsImplicitProvider = None
    HJLearnableH0Provider = None
    IsochroneLearnableH0 = None
    LearnableH0Module = None
    PairActionsImplicitProvider = None
    create_hj_training_factories = None
    create_hj_training_system = None
    create_learnable_h0_training_factories = None
from .eiv_adaptor import ErrorsInVariablesAdaptor
from .implicit_solve_provider import ImplicitSolveProvider
from .integration_adaptors import LeapfrogStepAdaptor
from .lagrangian_adaptor import LagrangianStepAdaptor
from .linearization_audit import (
    LinearizationError,
    ResidualLinearizationReport,
    assert_residual_linearization,
    audit_residual_linearization,
)
from .loss_adaptors import AutoLossAdaptor, LossAdaptor
from .masked_adaptor import (
    MaskedProviderAdaptor,
    freeze_outputs,
    freeze_parameters,
    freeze_segments,
    freeze_types,
)
from .outer_function_adaptor import OuterFunctionAdaptor
from .PDE_adaptors import (
    EulerLagrangePDESegmentedAdaptor,
    FokkerPlanck1D_SegmentedAdaptor,
    FokkerPlanck2D_SegmentedAdaptor,
    LinearJetCoefficients,
    LinearJetPDESegmentedAdaptor,
    PDEAutogradAdaptor,
    PDESegmentedAdaptor,
    TimePDESegmentedAdaptor,
)
from .PDE_BCs import NeumannBC, PDESegmentedAdaptorBC, PeriodicBC
from .pendulum_adaptors import (
    PendulumActionFinder1D,
    PendulumActionsImplicitProvider,
    PendulumAngleLinearityImplicitProvider,
    PendulumPairActionsImplicitProvider,
)
from .prior_adaptors import PriorResidualProvider
from .residuals_adaptor import (
    ConcatenatedResidualTransform,
    CosSinResidualTransform,
    ElementwiseResidualTransform,
    IdentityResidualTransform,
    ResidualTransform,
    ResidualTransformAdaptor,
)
from .resnet_block_adaptor import ResNetBlockAdaptor
from .selectors import (
    CompositeSelector,
    IndexSelector,
    NamePatternSelector,
    OutputSelector,
    ParameterSelector,
    SegmentSelector,
    TypeSelector,
    mask_from_selector,
)
from .sequential_adaptors import SequentialAdaptor
from .sindy_adaptors import AnalyticSINDy, GatedSINDy, Identity, Power
from .sobolev_residual import SobolevGradientAdaptor
from .stacking_adaptors import DualSegmentedAdaptor, SingleSegmentedAdaptor
from .symplectic_adaptor import SymplecticShearAdaptor
from .varpro_adaptors import VarProAdaptor

__all__ = ['get_detailed_dims', 'LAProvider', 'SegmentedAdaptor', 'AbsOutputAdaptor', 'SingleSegmentedAdaptor', 'DualSegmentedAdaptor',
           'AutogradAdaptor', 'VectorizedAutogradAdaptor', 'LossAdaptor', 'AutoLossAdaptor', 'ErrorsInVariablesAdaptor', 'SobolevGradientAdaptor', 'SequentialAdaptor',
           'IdentityAdaptor', 'ConcatAdaptor',
           'CoordinateMapAdaptor',
           # Coordinate maps
           'CoordinateMap', 'IdentityMap', 'SelectMap', 'AffineMap', 'LinearAffineMap',
           'RotateMap', 'QuadraticFormMap', 'LogMonomialMap',
           'AngleFourierMap', 'SafeUnitVectorMap', 'ConcatMap', 'ChainMap',
           'DynamicsSequentialAdaptor', 'DynamicsStageSequentialAdaptor', 'DynamicsMultipleShootingAdaptor',
           'VarProAdaptor', 'LeapfrogStepAdaptor', 'LagrangianStepAdaptor', 'ActionAnglesAdaptor', 'ActionAnglesImplicitProvider', 'ActionAngleResidualTransform',
           'HJImplicitProvider', 'HJInvariantsImplicitProvider', 'PairActionsImplicitProvider', 'AngleLinearityImplicitProvider', 'create_hj_training_factories', 'create_hj_training_system',
           'ImplicitSolveProvider', 'PDESegmentedAdaptor', 'TimePDESegmentedAdaptor',
           'LinearJetCoefficients', 'LinearJetPDESegmentedAdaptor',
           'EulerLagrangePDESegmentedAdaptor', 'FokkerPlanck1D_SegmentedAdaptor', 'FokkerPlanck2D_SegmentedAdaptor', 'PDEAutogradAdaptor',
           'PDESegmentedAdaptorBC', 'PeriodicBC', 'NeumannBC', 'EulerLagrangeAutogradAdaptor', 'AnalyticSINDy',
           'GatedSINDy', 'Identity', 'Power', 'LogTransformAdaptor', 'AsinhTransformAdaptor', 'IdentityTransformAdaptor', 'InputTransformAdaptor', 'OutputLinkAdaptor', 'NormalizedTiltAdaptor', 'ExpLink', 'SigmoidLink', 'IdentityLogEnvelope', 'DiagonalGaussianLogEnvelope',
           # Observation transforms
           'ObservationTransform', 'ObservationTransformAdaptor', 'LinearProjectionTransform',
           'PatchStencilBuilder', 'PatchResidualProvider', 'PriorResidualProvider',
           'LikelihoodFamily', 'GaussianFamily', 'PoissonFamily', 'BinomialFamily', 'CensoredGaussianFamily', 'ObservationModelProvider',
           'segment_observability', 'window_invisible_segments', 'rank_segments_by_observed_gain',
           'windowed_affine_seed', 'adjoint_canonical_growth',
           'observed_information', 'effective_dimension', 'ambiguity_modes',
           'latent_envelope', 'ambiguity_report',
           'WindowedVarProProvider',
           'ResponseOperator', 'IdentityResponse', 'DenseResponse', 'ComposedResponse',
           'SparseRowOperator', 'mask_response', 'binning_response', 'convolution_response', 'FFTConvolutionResponse',
           'OuterFunctionAdaptor',
           'ResNetBlockAdaptor', 'SymplecticShearAdaptor',
           # Residual transforms
           'ResidualTransform', 'ResidualTransformAdaptor', 'IdentityResidualTransform',
           'ElementwiseResidualTransform', 'CosSinResidualTransform', 'ConcatenatedResidualTransform',
           # Masked adaptor and selectors
           'MaskedProviderAdaptor', 'freeze_parameters', 'freeze_segments', 'freeze_outputs', 'freeze_types',
           'ParameterSelector', 'IndexSelector', 'SegmentSelector', 'TypeSelector',
           'OutputSelector', 'NamePatternSelector', 'CompositeSelector', 'mask_from_selector',
           # SPLA provider protocols
           'SPLAAtomicHingeProvider', 'SPLAParameterBlockProvider',
           'SPLASolverBlockProvider', 'SPLANormalMatmatProvider',
           'SPLASelectedNormalProvider', 'SPLADiagJTJProvider',
           'SPLACacheSemanticsProvider',
           'SPLAResidualProductProvider', 'SPLADirectPriorCurvatureProvider',
           # Residual derivative audits
           'LinearizationError', 'ResidualLinearizationReport',
           'audit_residual_linearization', 'assert_residual_linearization',
           # Pendulum adaptors (1D HJ demonstration)
           'PendulumActionFinder1D', 'PendulumActionsImplicitProvider',
           'PendulumPairActionsImplicitProvider', 'PendulumAngleLinearityImplicitProvider']

from ._types import ParamBlock, as_block, block_get

__all__ += ["ParamBlock","as_block","block_get"]
