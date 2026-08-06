# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.patch_residuals import PatchResidualProvider, PatchStencilBuilder

torch.set_default_dtype(torch.float64)


def _make_setup():
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=6,
        model_scale=0.15,
        dtype=torch.float64,
        device=device,
    ).to(device)
    base = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))

    torch.manual_seed(311)
    x = torch.randn(14, 2, dtype=torch.float64, device=device)
    y = torch.sin(x[:, :1]) + 0.15 * x[:, 1:2]
    ops = PatchStencilBuilder(k=6, include_mean=True, include_slope=True, include_quad=False).build(x)
    lambdas = {"mean": 0.7, "slope": 0.25}
    patch = PatchResidualProvider(
        base,
        operators=ops,
        full_data=(x, y, None),
        lambda_getter=lambda family: lambdas.get(str(family), 0.0),
    )
    return patch, base, x, y


def _flat_grad(grads, params):
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for p, g in zip(params, grads)
        ],
        dim=0,
    )


def _weighted_patch_scalar(provider, cache, weights):
    residuals = provider.residuals(cache, None, track_grad=True)
    return (torch.as_tensor(weights, device=residuals.device, dtype=residuals.dtype) * residuals).sum()


def test_patch_residual_exact_curvature_matches_fd_weighted_gradient_difference():
    patch, base, _x, _y = _make_setup()
    cache = patch.build_cache(None)
    params = list(base.base_model.parameters())
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()

    torch.manual_seed(312)
    v = torch.randn(patch.num_parameters(), dtype=theta0.dtype, device=theta0.device)
    v = v / v.norm().clamp_min(1e-12)
    w = torch.randn_like(patch.residuals(cache).detach())

    exact = patch.residual_hessian_jvp_from_cache(cache, v, correction_weights=w)
    v_tsop = base._provider_ostp_to_tsop(v).detach()

    eps = 5e-7
    try:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 + eps * v_tsop, params)
        patch._shared_base_cache.clear()
        cache_p = patch.build_cache(None)
        loss_p = _weighted_patch_scalar(patch, cache_p, w)
        grad_p = _flat_grad(torch.autograd.grad(loss_p, params, allow_unused=True), params)

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 - eps * v_tsop, params)
        patch._shared_base_cache.clear()
        cache_m = patch.build_cache(None)
        loss_m = _weighted_patch_scalar(patch, cache_m, w)
        grad_m = _flat_grad(torch.autograd.grad(loss_m, params, allow_unused=True), params)
    finally:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0, params)
        patch._shared_base_cache.clear()

    fd = base._tsop_to_provider_ostp((grad_p - grad_m) / (2.0 * eps))
    diff = (exact - fd).norm().item()
    scale = max(exact.norm().item(), fd.norm().item(), 1e-12)
    rel = diff / scale
    assert rel < 1e-2, f"PatchResidualProvider residual-Hessian JVP mismatch too large: rel={rel:.3e}"


def test_patch_residual_exact_curvature_accepts_column_blocks():
    patch, _base, _x, _y = _make_setup()
    cache = patch.build_cache(None)
    w = torch.randn_like(patch.residuals(cache).detach())

    torch.manual_seed(313)
    v0 = torch.randn(patch.num_parameters(), dtype=cache["x"].dtype, device=cache["x"].device)
    v1 = torch.randn(patch.num_parameters(), dtype=cache["x"].dtype, device=cache["x"].device)
    V = torch.stack((v0, v1), dim=1)

    hv_block = patch.residual_hessian_jvp_from_cache(cache, V, correction_weights=w)
    hv_cols = torch.stack(
        [
            patch.residual_hessian_jvp_from_cache(cache, v0, correction_weights=w),
            patch.residual_hessian_jvp_from_cache(cache, v1, correction_weights=w),
        ],
        dim=1,
    )
    assert hv_block.shape == V.shape
    assert torch.allclose(hv_block, hv_cols, rtol=1e-10, atol=1e-10)
