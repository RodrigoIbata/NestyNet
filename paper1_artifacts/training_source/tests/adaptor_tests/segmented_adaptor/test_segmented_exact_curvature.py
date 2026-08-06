# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor

torch.set_default_dtype(torch.float64)


def _make_setup():
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=8,
        model_scale=0.15,
        dtype=torch.float64,
        device=device,
    ).to(device)
    adaptor = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    torch.manual_seed(101)
    x = torch.randn(12, 2, dtype=torch.float64, device=device)
    y = torch.sin(x[:, :1]) + 0.05 * torch.randn(12, 1, dtype=torch.float64, device=device)
    return adaptor, x, y


def _flat_grad(grads, params):
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for p, g in zip(params, grads)
        ],
        dim=0,
    )


def test_segmented_residual_hessian_jvp_matches_fd_weighted_gradient_difference():
    adaptor, x, y = _make_setup()
    cache = adaptor.build_cache((x, y))
    params = list(adaptor.base_model.parameters())
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()

    torch.manual_seed(102)
    v = torch.randn(adaptor.num_parameters(), dtype=x.dtype, device=x.device)
    v = v / v.norm().clamp_min(1e-12)
    w = torch.randn_like(adaptor._exact_residuals_with_graph(cache).detach())

    exact = adaptor.residual_hessian_jvp_from_cache(cache, v, correction_weights=w)
    v_tsop = adaptor._provider_ostp_to_tsop(v).detach()

    eps = 5e-7
    try:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 + eps * v_tsop, params)
        cache_p = adaptor.build_cache((x, y))
        loss_p = (w * adaptor._exact_residuals_with_graph(cache_p)).sum()
        grad_p = _flat_grad(torch.autograd.grad(loss_p, params, allow_unused=True), params)

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 - eps * v_tsop, params)
        cache_m = adaptor.build_cache((x, y))
        loss_m = (w * adaptor._exact_residuals_with_graph(cache_m)).sum()
        grad_m = _flat_grad(torch.autograd.grad(loss_m, params, allow_unused=True), params)
    finally:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0, params)

    fd = adaptor._tsop_to_provider_ostp((grad_p - grad_m) / (2.0 * eps))
    diff = (exact - fd).norm().item()
    scale = max(exact.norm().item(), fd.norm().item(), 1e-12)
    rel = diff / scale
    assert rel < 5e-3, f"SegmentedAdaptor residual-Hessian JVP mismatch too large: rel={rel:.3e}"


def test_segmented_residual_hessian_jvp_accepts_column_blocks():
    adaptor, x, y = _make_setup()
    cache = adaptor.build_cache((x, y))
    w = torch.randn_like(adaptor._exact_residuals_with_graph(cache).detach())

    torch.manual_seed(103)
    v0 = torch.randn(adaptor.num_parameters(), dtype=x.dtype, device=x.device)
    v1 = torch.randn(adaptor.num_parameters(), dtype=x.dtype, device=x.device)
    V = torch.stack((v0, v1), dim=1)

    hv_block = adaptor.residual_hessian_jvp_from_cache(cache, V, correction_weights=w)
    hv_cols = torch.stack(
        [
            adaptor.residual_hessian_jvp_from_cache(cache, v0, correction_weights=w),
            adaptor.residual_hessian_jvp_from_cache(cache, v1, correction_weights=w),
        ],
        dim=1,
    )
    assert hv_block.shape == V.shape
    assert torch.allclose(hv_block, hv_cols, rtol=1e-10, atol=1e-10)
