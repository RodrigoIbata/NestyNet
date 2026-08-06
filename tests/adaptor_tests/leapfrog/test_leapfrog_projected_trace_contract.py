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


def _mk_leapfrog(*, d=2, num_segments=3, h=1e-2):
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
    return LeapfrogStepAdaptor(pot, h, trainable=True)


def _build_cache(model, z):
    y = torch.zeros_like(z)
    return model.build_cache((z, y))


def _projected_trace_with_graph(model, z, Q, out_dim):
    with torch.enable_grad():
        z_req = z.detach().requires_grad_(True)
        f = model(z_req)[:, out_dim : out_dim + 1]
        f_sum = f.sum()
        if not f_sum.requires_grad:
            return torch.zeros(z.shape[0], 1, dtype=z.dtype, device=z.device)

        g = torch.autograd.grad(
            f_sum, z_req, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        if g is None:
            g = torch.zeros_like(z_req)

        if Q.dim() == 4:
            Q_use = Q[:, out_dim] if Q.size(1) != 1 else Q[:, 0]
        else:
            Q_use = Q

        F = torch.einsum("bji,bj->bi", Q_use, g)
        div_terms = []
        for i in range(z.shape[1]):
            Fi_sum = F[:, i].sum()
            if not Fi_sum.requires_grad:
                div_terms.append(torch.zeros(z.shape[0], dtype=z.dtype, device=z.device))
                continue
            dFi_dz = torch.autograd.grad(
                Fi_sum, z_req, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            if dFi_dz is None:
                dFi_dz = torch.zeros_like(z_req)
            div_terms.append(dFi_dz[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_leapfrog_projected_trace_matches_autograd(projection_mode):
    torch.manual_seed(2026)

    model = _mk_leapfrog(d=2, num_segments=3, h=1e-2)
    z = torch.randn(2, 4, dtype=torch.float64)
    cache = _build_cache(model, z)

    if projection_mode == "3d":
        Q = torch.randn(z.shape[0], z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)
    else:
        Q = torch.randn(z.shape[0], cache["O"], z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)

    cache["trace_projection"] = Q.clone()
    val_all = model.grad_grad_trace_from_cache(cache, out_dim=None)

    assert val_all.shape == (z.shape[0], cache["O"])
    for out_dim in range(cache["O"]):
        ref = _projected_trace_with_graph(model, z, Q, out_dim).reshape(-1)
        val_one = model.grad_grad_trace_from_cache(cache, out_dim=out_dim).reshape(-1)
        assert torch.allclose(val_all[:, out_dim], ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(val_one, ref, atol=1e-10, rtol=0.0)
