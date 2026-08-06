# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import (
    DynamicsSequentialAdaptor,
    DynamicsStageSequentialAdaptor,
    SegmentedAdaptor,
)
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor

torch.set_default_dtype(torch.float64)


def _mk_potential(*, d=1, num_segments=4):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.2,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=d,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_steps(*, d=1, num_segments=4, num_stages=2, h=1e-2):
    pot = _mk_potential(d=d, num_segments=num_segments)
    stages = [LeapfrogStepAdaptor(pot, h, trainable=True)]
    for _ in range(1, num_stages):
        stages.append(LeapfrogStepAdaptor(pot, h, trainable=False))
    return stages


def _flat_grad(grads, params):
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for p, g in zip(params, grads)
        ],
        dim=0,
    )


def _weighted_exact_scalar(model, data, weights):
    cache = model.build_cache(data)
    residuals = model._exact_residuals_with_graph(cache)
    return (torch.as_tensor(weights, device=residuals.device, dtype=residuals.dtype) * residuals).sum()


def test_dynamics_sequential_residual_hessian_jvp_matches_fd_weighted_gradient_difference():
    torch.manual_seed(41)

    model = DynamicsSequentialAdaptor(*_mk_steps(num_stages=3))
    x = torch.randn(3, 2)
    y = x + 1e-2 * torch.randn_like(x)
    data = (x, y)
    cache = model.build_cache(data)
    params = list(model._bm0.parameters())
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()

    torch.manual_seed(42)
    v = torch.randn(model.num_parameters(), dtype=x.dtype, device=x.device)
    v = v / v.norm().clamp_min(1e-12)
    w = torch.randn_like(model._exact_residuals_with_graph(cache).detach())

    exact = model.residual_hessian_jvp_from_cache(cache, v, correction_weights=w)
    v_tsop = model._provider_ostp_to_tsop(v).detach()

    eps = 5e-7
    try:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 + eps * v_tsop, params)
        loss_p = _weighted_exact_scalar(model, data, w)
        grad_p = _flat_grad(torch.autograd.grad(loss_p, params, allow_unused=True), params)

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 - eps * v_tsop, params)
        loss_m = _weighted_exact_scalar(model, data, w)
        grad_m = _flat_grad(torch.autograd.grad(loss_m, params, allow_unused=True), params)
    finally:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0, params)

    fd = model._tsop_to_provider_ostp((grad_p - grad_m) / (2.0 * eps))
    diff = (exact - fd).norm().item()
    scale = max(exact.norm().item(), fd.norm().item(), 1e-12)
    rel = diff / scale
    assert rel < 5e-3, f"DynamicsSequentialAdaptor residual-Hessian JVP mismatch too large: rel={rel:.3e}"


def test_dynamics_stage_residual_hessian_jvp_matches_fd_weighted_gradient_difference_prefix():
    torch.manual_seed(51)

    model = DynamicsStageSequentialAdaptor(*_mk_steps(num_stages=3), loss_mode="prefix")
    x = torch.randn(2, 2)
    y = torch.randn(2, 3, 2, dtype=x.dtype, device=x.device)
    data = (x, y)
    cache = model.build_cache(data)
    params = list(model._bm0.parameters())
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()

    torch.manual_seed(52)
    v = torch.randn(model.num_parameters(), dtype=x.dtype, device=x.device)
    v = v / v.norm().clamp_min(1e-12)
    w = torch.randn_like(model._exact_residuals_with_graph(cache).detach())

    exact = model.residual_hessian_jvp_from_cache(cache, v, correction_weights=w)
    v_tsop = model._provider_ostp_to_tsop(v).detach()

    eps = 5e-7
    try:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 + eps * v_tsop, params)
        loss_p = _weighted_exact_scalar(model, data, w)
        grad_p = _flat_grad(torch.autograd.grad(loss_p, params, allow_unused=True), params)

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 - eps * v_tsop, params)
        loss_m = _weighted_exact_scalar(model, data, w)
        grad_m = _flat_grad(torch.autograd.grad(loss_m, params, allow_unused=True), params)
    finally:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0, params)

    fd = model._tsop_to_provider_ostp((grad_p - grad_m) / (2.0 * eps))
    diff = (exact - fd).norm().item()
    scale = max(exact.norm().item(), fd.norm().item(), 1e-12)
    rel = diff / scale
    assert rel < 5e-3, f"DynamicsStageSequentialAdaptor residual-Hessian JVP mismatch too large: rel={rel:.3e}"


def test_dynamics_stage_residual_hessian_jvp_accepts_column_blocks():
    torch.manual_seed(61)

    model = DynamicsStageSequentialAdaptor(*_mk_steps(num_stages=3), loss_mode="prefix")
    x = torch.randn(2, 2)
    y = torch.randn(2, 3, 2, dtype=x.dtype, device=x.device)
    cache = model.build_cache((x, y))
    w = torch.randn_like(model._exact_residuals_with_graph(cache).detach())

    torch.manual_seed(62)
    v0 = torch.randn(model.num_parameters(), dtype=x.dtype, device=x.device)
    v1 = torch.randn(model.num_parameters(), dtype=x.dtype, device=x.device)
    V = torch.stack((v0, v1), dim=1)

    hv_block = model.residual_hessian_jvp_from_cache(cache, V, correction_weights=w)
    hv_cols = torch.stack(
        [
            model.residual_hessian_jvp_from_cache(cache, v0, correction_weights=w),
            model.residual_hessian_jvp_from_cache(cache, v1, correction_weights=w),
        ],
        dim=1,
    )
    assert hv_block.shape == V.shape
    assert torch.allclose(hv_block, hv_cols, rtol=1e-10, atol=1e-10)
