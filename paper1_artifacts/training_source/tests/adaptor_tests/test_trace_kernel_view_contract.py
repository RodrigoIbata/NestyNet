# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    ConcatAdaptor,
    CoordinateMapAdaptor,
    DynamicsMultipleShootingAdaptor,
    DynamicsSequentialAdaptor,
    DynamicsStageSequentialAdaptor,
    ExpLink,
    IdentityAdaptor,
    IdentityResidualTransform,
    IdentityTransformAdaptor,
    InputTransformAdaptor,
    LeapfrogStepAdaptor,
    LinearProjectionTransform,
    LossAdaptor,
    MaskedProviderAdaptor,
    NormalizedTiltAdaptor,
    ObservationTransformAdaptor,
    OutputLinkAdaptor,
    ResidualTransformAdaptor,
    SegmentedAdaptor,
    SequentialAdaptor,
)
from nestynet.adaptors.adaptor_utils import _TraceKernelView
from nestynet.adaptors.concatenation_adaptors import CatAdaptor
from nestynet.coords.maps import IdentityMap

torch.set_default_dtype(torch.float64)


def _mk_segmented(*, Nx=2, O=1, num_segments=5):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=O,
        Nx_size=Nx,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_xy(*, B=3, Nx=2, O=1):
    x = torch.randn(B, Nx)
    y = torch.zeros(B, O, dtype=x.dtype, device=x.device)
    return x, y


def _unsafe_wrappers():
    seg = _mk_segmented(Nx=2, O=1)

    x2, y1 = _mk_xy(B=3, Nx=2, O=1)
    obs_transform = LinearProjectionTransform(P=torch.ones(1, 1, 1, dtype=torch.float64), n_outputs=1)

    return [
        ("input_transform", InputTransformAdaptor(seg), (x2, y1)),
        ("identity_target_transform", IdentityTransformAdaptor(seg), (x2, y1)),
        ("residual_transform", ResidualTransformAdaptor(seg, IdentityResidualTransform(n_out=1)), (x2, y1)),
        ("observation_transform", ObservationTransformAdaptor(seg, obs_transform), (x2, y1)),
        ("coordinate_map", CoordinateMapAdaptor(seg, IdentityMap()), (x2, y1)),
    ]


def _safe_wrappers():
    seg = _mk_segmented(Nx=2, O=1)
    seq0 = _mk_segmented(Nx=2, O=2)
    seq1 = _mk_segmented(Nx=2, O=1)
    seg_a = _mk_segmented(Nx=2, O=1)
    seg_b = _mk_segmented(Nx=2, O=1)
    pot_dyn = _mk_segmented(Nx=1, O=1)
    x, y = _mk_xy(B=3, Nx=2, O=1)
    y_concat = torch.zeros(3, 3, dtype=x.dtype, device=x.device)
    y_cat = torch.zeros(3, 2, dtype=x.dtype, device=x.device)
    x_dyn = torch.randn(2, 2, dtype=x.dtype, device=x.device)
    y_dyn = torch.zeros_like(x_dyn)
    y_dyn_prefix = torch.zeros(2, 2, 2, dtype=x.dtype, device=x.device)
    x_ms = torch.randn(1, 2, dtype=x.dtype, device=x.device)
    y_ms_prefix = torch.zeros(1, 2, 2, dtype=x.dtype, device=x.device)

    masked = MaskedProviderAdaptor(seg, free_idx=torch.arange(seg.num_parameters()))
    loss = LossAdaptor(
        seg,
        phi=lambda f, y_true: y_true - f,
        dphi_df=lambda f, y_true: torch.ones_like(f),
    )
    concat = ConcatAdaptor([IdentityAdaptor(), seg])
    cat = CatAdaptor([seg_a, seg_b])
    sequential = SequentialAdaptor(seq0, seq1)
    output_link = OutputLinkAdaptor(_mk_segmented(Nx=2, O=1), ExpLink())
    normalized_tilt = NormalizedTiltAdaptor(
        _mk_segmented(Nx=2, O=1),
        norm_points=torch.tensor(
            [[-0.5, -0.5], [0.0, 0.0], [0.4, -0.2], [0.7, 0.5]],
            dtype=torch.float64,
        ),
        norm_weights=torch.tensor([0.2, 0.3, 0.1, 0.4], dtype=torch.float64),
        mass_target=1.0,
    )
    dyn_step0 = LeapfrogStepAdaptor(pot_dyn, 0.1, trainable=True)
    dyn_step1 = LeapfrogStepAdaptor(pot_dyn, 0.1, trainable=False)
    dynamics_sequential = DynamicsSequentialAdaptor(dyn_step0, dyn_step1)
    dynamics_stage = DynamicsStageSequentialAdaptor(
        LeapfrogStepAdaptor(pot_dyn, 0.1, trainable=True),
        LeapfrogStepAdaptor(pot_dyn, 0.1, trainable=False),
        loss_mode="prefix",
    )
    dynamics_multiple_shooting = DynamicsMultipleShootingAdaptor(
        LeapfrogStepAdaptor(pot_dyn, 0.1, trainable=True),
        LeapfrogStepAdaptor(pot_dyn, 0.1, trainable=False),
        boundaries=[0, 1, 2],
        state_dim=2,
        loss_mode="prefix",
        shot_batch_size=1,
        continuity_weight=1.0,
        shot_prior_weight=0.1,
    )

    return [
        ("output_link", output_link, output_link.build_cache((x, y))),
        ("normalized_tilt", normalized_tilt, normalized_tilt.build_cache((x, y))),
        ("masked", masked, masked.build_cache((x, y))),
        ("loss", loss, loss.build_cache((x, y))),
        ("concat", concat, concat.build_cache((x, y_concat))),
        ("cat", cat, cat.build_cache((x, y_cat))),
        ("sequential", sequential, sequential.build_cache((x, y))),
        ("dynamics_sequential", dynamics_sequential, dynamics_sequential.build_cache((x_dyn, y_dyn))),
        ("dynamics_stage", dynamics_stage, dynamics_stage.build_cache((x_dyn, y_dyn_prefix))),
        (
            "dynamics_multiple_shooting",
            dynamics_multiple_shooting,
            dynamics_multiple_shooting.build_cache((x_ms, y_ms_prefix)),
        ),
    ]


@pytest.mark.parametrize("name,wrapper,data", _unsafe_wrappers())
def test_trace_kernel_view_hides_cache_methods_for_wrapper_owned_caches(name, wrapper, data):
    _ = name  # keeps pytest ids readable
    cache = wrapper.build_cache(data)
    view = _TraceKernelView(wrapper)

    assert view._get("grad_analytic_jvp_from_cache") is None
    assert view._get("grad_grad_analytic_jvp_from_cache") is None
    assert view._get("grad_grad_trace_from_cache") is None
    assert not view.has_trace()

    with pytest.raises((AttributeError, TypeError)):
        _ = view.tr_H(cache, out_dim=None)


@pytest.mark.parametrize("name,wrapper,cache", _safe_wrappers())
def test_trace_kernel_view_preserves_explicit_or_delegated_trace_methods(name, wrapper, cache):
    _ = name
    view = _TraceKernelView(wrapper)

    assert view.has_trace()

    H = view.tr_H(cache, out_dim=None)
    d = view.tr_Hdiag(cache, out_dim=None)

    assert torch.is_tensor(H)
    assert torch.is_tensor(d)
    assert H.numel() > 0
    assert d.numel() > 0
