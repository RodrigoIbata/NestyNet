# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    DynamicsMultipleShootingAdaptor,
    DynamicsSequentialAdaptor,
    DynamicsStageSequentialAdaptor,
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


def _mk_steps(*, d=1, num_segments=3, num_stages=2, h=1e-2):
    pot = _mk_potential(d=d, num_segments=num_segments)
    stages = [LeapfrogStepAdaptor(pot, h, trainable=True)]
    for _ in range(1, num_stages):
        stages.append(LeapfrogStepAdaptor(pot, h, trainable=False))
    return stages


def _jtj_from_jvp(model, cache, *, out_dim=None):
    P = int(model.num_parameters())
    dev = cache["x"].device
    dt = cache["x"].dtype

    if P == 0:
        return (
            torch.zeros(0, 0, device=dev, dtype=dt),
            torch.zeros(0, device=dev, dtype=dt),
        )

    eye = torch.eye(P, device=dev, dtype=dt)
    cols = [model.jvp(cache, eye[i], out_dim=out_dim).reshape(-1) for i in range(P)]
    J = torch.stack(cols, dim=1)
    return J.t().matmul(J), (J * J).sum(dim=0)


@pytest.mark.parametrize("out_dim", [None, 0, 1])
def test_dynamics_sequential_dense_diag_match_jvp(out_dim):
    torch.manual_seed(1701)

    model = DynamicsSequentialAdaptor(*_mk_steps(num_stages=2))
    x = torch.randn(2, 2)
    y = torch.zeros_like(x)
    cache = model.build_cache((x, y))

    H_ref, d_ref = _jtj_from_jvp(model, cache, out_dim=out_dim)
    H_an = model.dense(cache, out_dim=out_dim)
    d_an = model.diag(cache, out_dim=out_dim).reshape(-1)

    assert H_an.shape == H_ref.shape
    assert d_an.shape == d_ref.shape
    assert torch.allclose(H_an, H_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(d_an, d_ref, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("loss_mode", ["terminal", "prefix"])
@pytest.mark.parametrize("out_dim", [None, 0, 1])
def test_dynamics_stage_sequential_dense_diag_match_jvp(loss_mode, out_dim):
    torch.manual_seed(2718)

    model = DynamicsStageSequentialAdaptor(*_mk_steps(num_stages=2), loss_mode=loss_mode)
    x = torch.randn(2, 2)
    if loss_mode == "prefix":
        y = torch.zeros(2, 2, 2, dtype=x.dtype, device=x.device)
    else:
        y = torch.zeros(2, 2, dtype=x.dtype, device=x.device)
    cache = model.build_cache((x, y))

    H_ref, d_ref = _jtj_from_jvp(model, cache, out_dim=out_dim)
    H_an = model.dense(cache, out_dim=out_dim)
    d_an = model.diag(cache, out_dim=out_dim).reshape(-1)

    assert H_an.shape == H_ref.shape
    assert d_an.shape == d_ref.shape
    assert torch.allclose(H_an, H_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(d_an, d_ref, atol=1e-12, rtol=0.0)


def test_dynamics_multiple_shooting_dense_diag_match_jvp():
    torch.manual_seed(3141)

    model = DynamicsMultipleShootingAdaptor(
        *_mk_steps(num_stages=2),
        boundaries=[0, 1, 2],
        state_dim=2,
        loss_mode="prefix",
        shot_batch_size=1,
        continuity_weight=1.0,
        shot_prior_weight=0.25,
    )
    x = torch.randn(1, 2)
    y = torch.zeros(1, 2, 2, dtype=x.dtype, device=x.device)
    cache = model.build_cache((x, y))

    H_ref, d_ref = _jtj_from_jvp(model, cache, out_dim=None)
    H_an = model.dense(cache)
    d_an = model.diag(cache).reshape(-1)

    assert H_an.shape == H_ref.shape
    assert d_an.shape == d_ref.shape
    assert torch.allclose(H_an, H_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(d_an, d_ref, atol=1e-12, rtol=0.0)
