# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)


def _mk_model():
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=2,
        Nx_size=3,
        num_segments=4,
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
    )
    return net.base_model


def _mk_scalar_model():
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=4,
        num_segments=4,
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
    )
    return net.base_model


def _scalar_hessian_with_graph(scalar, x):
    g = torch.autograd.grad(scalar.sum(), x, create_graph=True, retain_graph=True, allow_unused=True)[0]
    if g is None:
        g = torch.zeros_like(x)

    rows = []
    for i in range(x.shape[1]):
        gi = torch.autograd.grad(g[:, i].sum(), x, create_graph=True, retain_graph=True, allow_unused=True)[0]
        if gi is None:
            gi = torch.zeros_like(x)
        rows.append(gi)
    H = torch.stack(rows, dim=1)
    return 0.5 * (H + H.transpose(-1, -2))


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_g_model_weighted_trace_hessian_hessian_matches_autograd(projection_mode):
    torch.manual_seed(2029)

    bm = _mk_model()
    x = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
    y = torch.zeros(3, 2, dtype=torch.float64)
    segments = torch.arange(3, dtype=torch.long)
    cache = bm.build_cache((x, y), segments)

    if projection_mode == "3d":
        W = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        W = torch.randn(x.shape[0], cache["O"], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    H_all = bm.weighted_trace_hessians_hessian_from_cache(cache, W, out_dim=None)
    assert H_all.shape == (x.shape[0], cache["O"], x.shape[1], x.shape[1])

    for out_dim in range(cache["O"]):
        scalar = bm.weighted_trace_hessians_from_cache(cache, W, out_dim=out_dim).reshape(-1)
        H_ref = _scalar_hessian_with_graph(scalar, x)
        H_an = bm.weighted_trace_hessians_hessian_from_cache(cache, W, out_dim=out_dim)
        assert torch.allclose(H_all[:, out_dim], H_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_an, H_ref, atol=1e-10, rtol=0.0)


def test_g_model_scalar_projection_batch_matches_individual_calls():
    torch.manual_seed(2030)

    bm = _mk_scalar_model()
    x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    y = torch.zeros(5, 1, dtype=torch.float64)
    segments = torch.arange(4, dtype=torch.long)
    cache = bm.build_cache((x, y), segments)

    Kproj = 6
    W = torch.randn(x.shape[0], Kproj, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    val_batch = bm.weighted_trace_hessians_from_cache(cache, W, out_dim=0)
    grad_batch = bm.hessian_directional_derivative_from_cache(cache, W, out_dim=0)
    hess_batch = bm.weighted_trace_hessians_hessian_from_cache(cache, W, out_dim=0)

    assert val_batch.shape == (x.shape[0], Kproj)
    assert grad_batch.shape == (x.shape[0], Kproj, x.shape[1])
    assert hess_batch.shape == (x.shape[0], Kproj, x.shape[1], x.shape[1])

    for k in range(Kproj):
        Wk = W[:, k]
        val_one = bm.weighted_trace_hessians_from_cache(cache, Wk, out_dim=0)
        grad_one = bm.hessian_directional_derivative_from_cache(cache, Wk, out_dim=0)
        hess_one = bm.weighted_trace_hessians_hessian_from_cache(cache, Wk, out_dim=0)
        assert torch.allclose(val_batch[:, k], val_one, atol=1e-10, rtol=0.0)
        assert torch.allclose(grad_batch[:, k], grad_one, atol=1e-10, rtol=0.0)
        assert torch.allclose(hess_batch[:, k], hess_one, atol=1e-10, rtol=0.0)
