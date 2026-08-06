# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for the exact-autograd Lagrangian adaptor variant."""

import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.lagrangian_adaptor import LagrangianStepAdaptor
from nestynet.adaptors.lagrangian_adaptor_exact import LagrangianStepAdaptorExactJac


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
    torch.manual_seed(7)
    z0 = torch.randn(10, 2, dtype=torch.float64, device=device)
    zT = z0 + 1e-3 * torch.randn_like(z0)
    return lag, z0, zT


def test_exact_build_cache_shapes():
    lag, z0, zT = _make_setup()
    adaptor = LagrangianStepAdaptorExactJac(
        lag, h=0.01, trainable=True, reg_M=0.0, reg_Hvq=0.0, autograd_jac_chunk=16
    )
    cache = adaptor.build_cache((z0, zT))
    assert cache["r"].shape == zT.shape
    assert cache["jac"].shape[0] == z0.shape[0]
    assert cache["jac"].shape[1] == z0.shape[1]
    assert cache["jac"].shape[2] == adaptor.num_parameters()


def test_exact_reg_rows_shapes():
    lag, z0, zT = _make_setup()
    adaptor = LagrangianStepAdaptorExactJac(
        lag, h=0.01, trainable=True, reg_M=1e-2, reg_Hvq=1e-2, autograd_jac_chunk=16
    )
    cache = adaptor.build_cache((z0, zT))
    d = z0.shape[1] // 2
    expected_rows = 2 * d + d * d + d * d
    assert cache["r"].shape == (z0.shape[0], expected_rows)
    assert cache["jac"].shape == (z0.shape[0], expected_rows, adaptor.num_parameters())
    assert cache["O"] == expected_rows


def test_exact_matches_fd_jacobian_dynamics_rows():
    lag, z0, zT = _make_setup()
    fd = LagrangianStepAdaptor(lag, h=0.01, trainable=True, reg_M=0.0, reg_Hvq=0.0)
    exact = LagrangianStepAdaptorExactJac(
        lag, h=0.01, trainable=True, reg_M=0.0, reg_Hvq=0.0, autograd_jac_chunk=16
    )
    c_fd = fd.build_cache((z0, zT))
    c_ex = exact.build_cache((z0, zT))
    j_fd = c_fd["jac"]
    j_ex = c_ex["jac"]
    diff = (j_fd - j_ex).abs().max().item()
    scale = max(j_fd.abs().max().item(), j_ex.abs().max().item(), 1e-12)
    rel = diff / scale
    assert rel < 2e-2, f"Exact/FD Jacobians diverge too much: rel={rel:.3e}"
