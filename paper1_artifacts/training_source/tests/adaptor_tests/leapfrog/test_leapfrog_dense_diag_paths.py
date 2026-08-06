# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor

torch.set_default_dtype(torch.float64)


def _mk_leapfrog(*, d=2, num_segments=3, h=1e-2, trainable=True):
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=d,
        num_segments=num_segments,
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
    )
    segs = torch.arange(net.base_model.num_segments, dtype=torch.long)
    pot = SegmentedAdaptor(net, segments=segs)
    return LeapfrogStepAdaptor(pot, h, trainable=trainable)


def _build_cache(model, z):
    y = torch.zeros_like(z)
    return model.build_cache((z, y))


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


@pytest.mark.parametrize("out_dim", [None, 0, 3])
def test_leapfrog_dense_diag_match_jvp(out_dim):
    torch.manual_seed(4242)

    model = _mk_leapfrog(d=2, num_segments=3, h=1e-2, trainable=True)
    z = torch.randn(3, 4, dtype=torch.float64)
    cache = _build_cache(model, z)

    H_ref, d_ref = _jtj_from_jvp(model, cache, out_dim=out_dim)
    H_an = model.dense(cache, out_dim=out_dim)
    d_an = model.diag(cache, out_dim=out_dim).reshape(-1)

    assert H_an.shape == H_ref.shape
    assert d_an.shape == d_ref.shape
    assert torch.allclose(H_an, H_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(d_an, d_ref, atol=1e-12, rtol=0.0)
