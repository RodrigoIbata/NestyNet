# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import numpy as np
import torch

import nestynet
from nestynet.coords.maps import RotateMap

torch.set_default_dtype(torch.float64)


def _make_model_and_data():
    torch.manual_seed(2031)
    net = nestynet.nets.NestyNet_Model(
        model_base_name="T_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    bm = net.base_model
    x = 0.4 * torch.randn(3, 2, dtype=torch.float64)
    segments = torch.arange(3)
    return bm, x, segments


def _assert_close(actual, expected, *, atol=1e-9, rtol=0.0):
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol), (
        f"max|delta|={float((actual - expected).abs().max())}"
    )


def _gauss_legendre_integral(model, x, lower, upper, *, dim=None, v=None, t0=None, order=96):
    pts, weights = np.polynomial.legendre.leggauss(order)
    pts = torch.as_tensor(pts, dtype=x.dtype, device=x.device)
    weights = torch.as_tensor(weights, dtype=x.dtype, device=x.device)
    t = 0.5 * (upper - lower) * pts + 0.5 * (upper + lower)
    w = 0.5 * (upper - lower) * weights

    if dim is not None:
        xq = x.unsqueeze(1).repeat(1, order, 1)
        xq[:, :, dim] = t
    else:
        vv = torch.as_tensor(v, dtype=x.dtype, device=x.device).view(1, 1, -1)
        t0v = torch.as_tensor(t0, dtype=x.dtype, device=x.device).reshape(-1, 1, 1)
        xq = x.unsqueeze(1) + vv * (t.view(1, -1, 1) - t0v)

    vals = model(xq.reshape(-1, x.shape[1])).reshape(x.shape[0], order, 1).squeeze(-1)
    return (vals * w).sum(dim=1, keepdim=True)


def test_integrate_dim_matches_gauss_legendre_quadrature():
    bm, x, segments = _make_model_and_data()
    lower, upper = -0.7, 0.8

    got = bm.integrate_dim(x, 0, lower, upper, segments=segments)
    ref = _gauss_legendre_integral(bm, x, lower, upper, dim=0)

    _assert_close(got, ref)
    _assert_close(bm.integrate_dim(x, 0, lower, upper, segments=segments, out_dim=0), got[:, 0])


def test_integrate_line_matches_gauss_legendre_quadrature():
    bm, x, segments = _make_model_and_data()
    v = torch.tensor([0.6, -0.35], dtype=torch.float64)
    t0 = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    lower, upper = -0.5, 0.9

    got = bm.integrate_line(x, v, t0, lower, upper, segments=segments)
    ref = _gauss_legendre_integral(bm, x, lower, upper, v=v, t0=t0)

    _assert_close(got, ref)
    _assert_close(bm.integrate_line(x, v, t0, lower, upper, segments=segments, out_dim=0), got[:, 0])


def test_integrate_mapped_axis_matches_gauss_legendre_quadrature():
    bm, x, segments = _make_model_and_data()
    lower, upper = -0.4, 0.6
    theta = 0.4
    R = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float64,
    )
    coord_map = RotateMap(R)

    got = bm.integrate_mapped_axis(x, coord_map, 1, lower, upper, segments=segments)

    pts, weights = np.polynomial.legendre.leggauss(96)
    pts = torch.as_tensor(pts, dtype=torch.float64)
    weights = torch.as_tensor(weights, dtype=torch.float64)
    t = 0.5 * (upper - lower) * pts + 0.5 * (upper + lower)
    w = 0.5 * (upper - lower) * weights
    zq = coord_map.forward(x).unsqueeze(1).repeat(1, pts.numel(), 1)
    zq[:, :, 1] = t
    xq = zq @ R
    ref = (bm(xq.reshape(-1, x.shape[1])).reshape(x.shape[0], pts.numel(), 1).squeeze(-1) * w).sum(
        dim=1, keepdim=True
    )

    _assert_close(got, ref)
    _assert_close(bm.integrate_mapped_axis(x, coord_map, 1, lower, upper, segments=segments, out_dim=0), got[:, 0])
