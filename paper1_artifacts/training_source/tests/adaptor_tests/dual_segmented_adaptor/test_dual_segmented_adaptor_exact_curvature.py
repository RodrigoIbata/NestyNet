# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import DualSegmentedAdaptor, SegmentedAdaptor

torch.set_default_dtype(torch.float64)


def _make_setup():
    device = torch.device("cpu")
    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=2,
        Nx_size=2,
        num_segments=5,
        model_scale=0.15,
        dtype=torch.float64,
        device=device,
    ).to(device)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=5,
        model_scale=0.15,
        dtype=torch.float64,
        device=device,
    ).to(device)
    stage0 = SegmentedAdaptor(stage0_model, segments=torch.arange(stage0_model.base_model.num_segments))
    stage1 = SegmentedAdaptor(stage1_model, segments=torch.arange(stage1_model.base_model.num_segments))
    dual = DualSegmentedAdaptor(stage0, stage1)

    torch.manual_seed(211)
    x = torch.randn(10, 2, dtype=torch.float64, device=device)
    y = torch.sin(x[:, :1]) + 0.1 * x[:, 1:2]
    return dual, x, y


def _flat_grad(grads, params):
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for p, g in zip(params, grads)
        ],
        dim=0,
    )


def test_dual_residual_hessian_jvp_matches_fd_weighted_gradient_difference():
    dual, x, y = _make_setup()
    cache = dual.build_cache((x, y))
    params = list(dual.base_model.parameters())
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()

    torch.manual_seed(212)
    v = torch.randn(dual.num_parameters(), dtype=x.dtype, device=x.device)
    v = v / v.norm().clamp_min(1e-12)
    w = torch.randn_like(dual._exact_residuals_with_graph(cache).detach())

    exact = dual.residual_hessian_jvp_from_cache(cache, v, correction_weights=w)
    v_tsop = dual._provider_ostp_to_tsop(v).detach()

    eps = 5e-7
    try:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 + eps * v_tsop, params)
        cache_p = dual.build_cache((x, y))
        loss_p = (w * dual._exact_residuals_with_graph(cache_p)).sum()
        grad_p = _flat_grad(torch.autograd.grad(loss_p, params, allow_unused=True), params)

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 - eps * v_tsop, params)
        cache_m = dual.build_cache((x, y))
        loss_m = (w * dual._exact_residuals_with_graph(cache_m)).sum()
        grad_m = _flat_grad(torch.autograd.grad(loss_m, params, allow_unused=True), params)
    finally:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0, params)

    fd = dual._tsop_to_provider_ostp((grad_p - grad_m) / (2.0 * eps))
    diff = (exact - fd).norm().item()
    scale = max(exact.norm().item(), fd.norm().item(), 1e-12)
    rel = diff / scale
    assert rel < 1e-2, f"DualSegmentedAdaptor residual-Hessian JVP mismatch too large: rel={rel:.3e}"


def test_dual_residual_hessian_jvp_accepts_column_blocks():
    dual, x, y = _make_setup()
    cache = dual.build_cache((x, y))
    w = torch.randn_like(dual._exact_residuals_with_graph(cache).detach())

    torch.manual_seed(213)
    v0 = torch.randn(dual.num_parameters(), dtype=x.dtype, device=x.device)
    v1 = torch.randn(dual.num_parameters(), dtype=x.dtype, device=x.device)
    V = torch.stack((v0, v1), dim=1)

    hv_block = dual.residual_hessian_jvp_from_cache(cache, V, correction_weights=w)
    hv_cols = torch.stack(
        [
            dual.residual_hessian_jvp_from_cache(cache, v0, correction_weights=w),
            dual.residual_hessian_jvp_from_cache(cache, v1, correction_weights=w),
        ],
        dim=1,
    )
    assert hv_block.shape == V.shape
    assert torch.allclose(hv_block, hv_cols, rtol=1e-10, atol=1e-10)
