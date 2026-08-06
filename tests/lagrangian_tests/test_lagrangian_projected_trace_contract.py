# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import LagrangianStepAdaptor, SegmentedAdaptor

torch.set_default_dtype(torch.float64)


def _mk_lagrangian_step(*, d=1, num_segments=3, h=1e-2):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=2 * d,
    )
    lag = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    return LagrangianStepAdaptor(lag, h=h, trainable=True)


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


def _state_jacobian_with_graph(model, z):
    with torch.enable_grad():
        z_req = z.detach().requires_grad_(True)
        f = model(z_req)
        rows = []
        for out_dim in range(f.shape[1]):
            g = torch.autograd.grad(
                f[:, out_dim].sum(), z_req, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            if g is None:
                g = torch.zeros_like(z_req)
            rows.append(g)
        return torch.stack(rows, dim=1)


def test_lagrangian_state_jacobian_matches_autograd():
    torch.manual_seed(2028)

    model = _mk_lagrangian_step(d=1, num_segments=3, h=1e-2)
    z = torch.randn(2, 2, dtype=torch.float64)
    cache = model.build_cache((z, torch.zeros_like(z)))

    J_ref = _state_jacobian_with_graph(model, z)
    J_an = model.grad(cache, out_dim=None)

    assert J_an.shape == J_ref.shape
    assert torch.allclose(J_an, J_ref, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_lagrangian_projected_trace_matches_autograd(projection_mode):
    torch.manual_seed(2027)

    model = _mk_lagrangian_step(d=1, num_segments=3, h=1e-2)
    z = torch.randn(2, 2, dtype=torch.float64)
    cache = model.build_cache((z, torch.zeros_like(z)))

    if projection_mode == "3d":
        Q = torch.randn(z.shape[0], z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)
    else:
        Q = torch.randn(z.shape[0], cache["f"].shape[1], z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)

    cache["trace_projection"] = Q.clone()
    val_all = model.grad_grad_trace_from_cache(cache, out_dim=None)

    assert val_all.shape == cache["f"].shape
    for out_dim in range(cache["f"].shape[1]):
        ref = _projected_trace_with_graph(model, z, Q, out_dim).reshape(-1)
        val_one = model.grad_grad_trace_from_cache(cache, out_dim=out_dim).reshape(-1)
        assert torch.allclose(val_all[:, out_dim], ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(val_one, ref, atol=1e-10, rtol=0.0)
