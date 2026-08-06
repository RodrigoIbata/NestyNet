# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import warnings

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    DynamicsMultipleShootingAdaptor,
    DynamicsSequentialAdaptor,
    DynamicsStageSequentialAdaptor,
    LagrangianStepAdaptor,
    SegmentedAdaptor,
)
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor

torch.set_default_dtype(torch.float64)


def _mk_potential(*, d=1, num_segments=3):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=d,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_lagrangian(*, d=1, num_segments=3):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=2 * d,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_steps(*, kind="leapfrog", d=1, num_segments=3, num_stages=2, h=1e-2):
    if kind == "leapfrog":
        pot = _mk_potential(d=d, num_segments=num_segments)
        stages = [LeapfrogStepAdaptor(pot, h, trainable=True)]
        stage_factory = lambda trainable: LeapfrogStepAdaptor(pot, h, trainable=trainable)
    elif kind == "lagrangian":
        lag = _mk_lagrangian(d=d, num_segments=num_segments)
        stages = [LagrangianStepAdaptor(lag, h, trainable=True)]
        stage_factory = lambda trainable: LagrangianStepAdaptor(lag, h, trainable=trainable)
    else:
        raise ValueError(f"Unknown step kind {kind}")

    for _ in range(1, num_stages):
        stages.append(stage_factory(False))
    return stages


@pytest.mark.parametrize(
    "step_kind,model,data",
    [
        (
            "leapfrog",
            lambda step_kind: DynamicsSequentialAdaptor(*_mk_steps(kind=step_kind, num_stages=2)),
            lambda x: (x, torch.zeros_like(x)),
        ),
        (
            "leapfrog",
            lambda step_kind: DynamicsStageSequentialAdaptor(
                *_mk_steps(kind=step_kind, num_stages=2), loss_mode="prefix"
            ),
            lambda x: (x, torch.zeros(x.size(0), 2, x.size(1), dtype=x.dtype, device=x.device)),
        ),
        (
            "leapfrog",
            lambda step_kind: DynamicsMultipleShootingAdaptor(
                *_mk_steps(kind=step_kind, num_stages=2),
                boundaries=[0, 1, 2],
                state_dim=2,
                loss_mode="prefix",
                shot_batch_size=1,
                continuity_weight=1.0,
                shot_prior_weight=0.25,
            ),
            lambda x: (x[:1], torch.zeros(1, 2, x.size(1), dtype=x.dtype, device=x.device)),
        ),
        (
            "lagrangian",
            lambda step_kind: DynamicsSequentialAdaptor(*_mk_steps(kind=step_kind, num_stages=2)),
            lambda x: (x, torch.zeros_like(x)),
        ),
        (
            "lagrangian",
            lambda step_kind: DynamicsStageSequentialAdaptor(
                *_mk_steps(kind=step_kind, num_stages=2), loss_mode="prefix"
            ),
            lambda x: (x, torch.zeros(x.size(0), 2, x.size(1), dtype=x.dtype, device=x.device)),
        ),
        (
            "lagrangian",
            lambda step_kind: DynamicsMultipleShootingAdaptor(
                *_mk_steps(kind=step_kind, num_stages=2),
                boundaries=[0, 1, 2],
                state_dim=2,
                loss_mode="prefix",
                shot_batch_size=1,
                continuity_weight=1.0,
                shot_prior_weight=0.25,
            ),
            lambda x: (x[:1], torch.zeros(1, 2, x.size(1), dtype=x.dtype, device=x.device)),
        ),
    ],
)
def test_dynamics_projected_trace_uses_fast_path_without_warning(step_kind, model, data):
    torch.manual_seed(404)

    x = torch.randn(2, 2, dtype=torch.float64)
    mdl = model(step_kind)
    cache = mdl.build_cache(data(x))
    cache["trace_projection"] = torch.randn(
        cache["x"].shape[0],
        cache["O"],
        cache["x"].shape[1],
        cache["x"].shape[1],
        dtype=cache["x"].dtype,
        device=cache["x"].device,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val = mdl.grad_grad_trace_from_cache(cache, out_dim=None)

    assert torch.is_tensor(val)
    assert not any("projected-trace fast path unavailable" in str(w.message) for w in caught)
