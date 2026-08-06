# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for native-analytic exact Lagrangian adaptor variant."""

import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.lagrangian_adaptor import LagrangianStepAdaptor
from nestynet.adaptors.lagrangian_adaptor_native_exact import LagrangianStepAdaptorNativeExactJac


def _make_setup():
    torch.set_default_dtype(torch.float64)
    device = torch.device("cpu")
    num_segments = 8
    net = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=num_segments,
        model_scale=0.1,
        dtype=torch.float64,
        device=device,
    ).to(device)
    lag = SegmentedAdaptor(net, segments=torch.arange(num_segments))
    torch.manual_seed(11)
    z0 = torch.randn(10, 2, dtype=torch.float64, device=device)
    zT = z0 + 1e-3 * torch.randn_like(z0)
    return lag, z0, zT


def _flat_grad(grads, params):
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for p, g in zip(params, grads)
        ],
        dim=0,
    )


def test_native_exact_build_cache_shapes():
    lag, z0, zT = _make_setup()
    adaptor = LagrangianStepAdaptorNativeExactJac(
        lag, h=0.01, trainable=True, reg_M=0.0, reg_Hvq=0.0, native_exact_chunk=16
    )
    cache = adaptor.build_cache((z0, zT))
    assert cache["r"].shape == zT.shape
    assert cache["jac"].shape[0] == z0.shape[0]
    assert cache["jac"].shape[1] == z0.shape[1]
    assert cache["jac"].shape[2] == adaptor.num_parameters()


def test_native_exact_reg_rows_shapes():
    lag, z0, zT = _make_setup()
    adaptor = LagrangianStepAdaptorNativeExactJac(
        lag, h=0.01, trainable=True, reg_M=1e-2, reg_Hvq=1e-2, native_exact_chunk=16
    )
    cache = adaptor.build_cache((z0, zT))
    d = z0.shape[1] // 2
    expected_rows = 2 * d + d * d + d * d
    assert cache["r"].shape == (z0.shape[0], expected_rows)
    assert cache["jac"].shape == (z0.shape[0], expected_rows, adaptor.num_parameters())
    assert cache["O"] == expected_rows


def test_native_exact_matches_fd_jacobian_dynamics_rows():
    lag, z0, zT = _make_setup()
    fd = LagrangianStepAdaptor(lag, h=0.01, trainable=True, reg_M=0.0, reg_Hvq=0.0)
    native = LagrangianStepAdaptorNativeExactJac(
        lag, h=0.01, trainable=True, reg_M=0.0, reg_Hvq=0.0, native_exact_chunk=16
    )
    c_fd = fd.build_cache((z0, zT))
    c_native = native.build_cache((z0, zT))
    j_fd = c_fd["jac"]
    j_native = c_native["jac"]
    diff = (j_fd - j_native).abs().max().item()
    scale = max(j_fd.abs().max().item(), j_native.abs().max().item(), 1e-12)
    rel = diff / scale
    assert rel < 2e-2, f"Native-exact/FD Jacobians diverge too much: rel={rel:.3e}"


def test_lagrangian_residual_hessian_jvp_matches_fd_weighted_gradient_difference():
    lag, z0, zT = _make_setup()
    adaptor = LagrangianStepAdaptorNativeExactJac(
        lag, h=0.01, trainable=True, reg_M=1e-2, reg_Hvq=1e-2, native_exact_chunk=16
    )

    cache = adaptor.build_cache((z0, zT))
    params = adaptor._trainable_params()
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()

    torch.manual_seed(17)
    v = torch.randn(adaptor.num_parameters(), dtype=z0.dtype, device=z0.device)
    v = v / v.norm().clamp_min(1e-12)
    w = torch.randn_like(cache["r"])

    exact = adaptor.residual_hessian_jvp_from_cache(
        cache,
        v,
        correction_weights=w,
    )

    v_tsop = adaptor._provider_ostp_to_tsop(v).detach()
    eps = 5e-7
    try:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 + eps * v_tsop, params)
        cache_p = adaptor.build_cache((z0, zT))
        loss_p = (w * cache_p["r"]).sum()
        grad_p = _flat_grad(torch.autograd.grad(loss_p, params, allow_unused=True), params)

        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0 - eps * v_tsop, params)
        cache_m = adaptor.build_cache((z0, zT))
        loss_m = (w * cache_m["r"]).sum()
        grad_m = _flat_grad(torch.autograd.grad(loss_m, params, allow_unused=True), params)
    finally:
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(theta0, params)

    fd = adaptor._tsop_to_provider_ostp((grad_p - grad_m) / (2.0 * eps))
    diff = (exact - fd).norm().item()
    scale = max(exact.norm().item(), fd.norm().item(), 1e-12)
    rel = diff / scale
    assert rel < 2e-3, f"Residual-Hessian JVP mismatch too large: rel={rel:.3e}"


def test_lagrangian_residual_hessian_jvp_accepts_column_blocks():
    lag, z0, zT = _make_setup()
    adaptor = LagrangianStepAdaptorNativeExactJac(
        lag, h=0.01, trainable=True, reg_M=1e-2, reg_Hvq=1e-2, native_exact_chunk=16
    )
    cache = adaptor.build_cache((z0, zT))
    w = torch.randn_like(cache["r"])

    torch.manual_seed(23)
    v0 = torch.randn(adaptor.num_parameters(), dtype=z0.dtype, device=z0.device)
    v1 = torch.randn(adaptor.num_parameters(), dtype=z0.dtype, device=z0.device)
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
