# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Closed-form (dilogarithm) integration audits for G_Model.

Checks `softplus_antiderivative` against direct quadrature of softplus and
against exact polylogarithm identities, and checks `integrate_dim` /
`integrate_line` against adaptive quadrature of the model, including the
degenerate zero-slope fallback.
"""

import math

import pytest
import torch
from scipy.integrate import dblquad, quad

import nestynet
from nestynet.utils.softplus_integrals import polylog_neg_exp, softplus_antiderivative

torch.set_default_dtype(torch.float64)


def _make_model(nx: int = 2, segments: int = 6, seed: int = 2031):
    torch.manual_seed(seed)
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=nx,
        num_segments=segments,
        model_scale=0.7,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    return net.base_model


def test_antiderivative_matches_softplus_quadrature():
    intervals = [(-8.0, -2.0), (-3.0, 4.0), (0.0, 7.5), (-25.0, 25.0)]
    for z1, z2 in intervals:
        ref, _ = quad(lambda t: math.log1p(math.exp(-abs(t))) + max(t, 0.0), z1, z2,
                      epsabs=1e-14, epsrel=1e-14, limit=300)
        z = torch.tensor([z1, z2], dtype=torch.float64)
        A = softplus_antiderivative(z)
        got = float(A[1] - A[0])
        assert abs(got - ref) <= 1e-12 * max(abs(ref), 1.0), (z1, z2, got, ref)


def test_antiderivative_zero_argument_and_mirror_identity():
    # Regression: u == 0 used to produce NaN through li2_01(1.0).
    vals = softplus_antiderivative(torch.tensor([0.0, 1e-300, -1e-300, 50.0, -50.0]))
    assert torch.isfinite(vals).all()
    assert abs(float(vals[0]) - math.pi**2 / 12.0) < 1e-15

    # Integrated mirror identity A(z) + A(-z) = z^2/2 + pi^2/6
    # (the dilogarithm inversion formula; integral lift of sp(z)-sp(-z)=z).
    z = torch.linspace(-30.0, 30.0, 241, dtype=torch.float64)
    lhs = softplus_antiderivative(z) + softplus_antiderivative(-z)
    rhs = 0.5 * z * z + math.pi**2 / 6.0
    assert float((lhs - rhs).abs().max()) < 1e-13 * float(rhs.max())


def test_integrate_dim_matches_model_quadrature():
    bm = _make_model()
    x0 = 0.5 * torch.randn(3, 2, dtype=torch.float64)
    lo, hi = -1.4, 2.2
    for dim in range(2):
        I = bm.integrate_dim(x0, dim, lo, hi).detach()
        for b in range(x0.shape[0]):
            def f(t, b=b, dim=dim):
                xx = x0[b].clone()
                xx[dim] = t
                with torch.no_grad():
                    return float(bm(xx.unsqueeze(0))[0, 0])

            ref, _ = quad(f, lo, hi, epsabs=1e-13, epsrel=1e-13, limit=300)
            assert abs(float(I[b, 0]) - ref) <= 1e-10 * max(abs(ref), 1.0)


def test_integrate_line_matches_model_quadrature():
    bm = _make_model(seed=2032)
    x0 = 0.4 * torch.randn(2, 2, dtype=torch.float64)
    v = torch.tensor([0.8, -1.3], dtype=torch.float64)
    t_lo, t_hi = -0.9, 1.6
    I = bm.integrate_line(x0, v, 0.0, t_lo, t_hi).detach()
    for b in range(x0.shape[0]):
        def f(t, b=b):
            xx = x0[b] + t * v
            with torch.no_grad():
                return float(bm(xx.unsqueeze(0))[0, 0])

        ref, _ = quad(f, t_lo, t_hi, epsabs=1e-13, epsrel=1e-13, limit=300)
        assert abs(float(I[b, 0]) - ref) <= 1e-10 * max(abs(ref), 1.0)


def test_polylog_neg_exp_against_mpmath():
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    z = torch.linspace(-30.0, 30.0, 61, dtype=torch.float64)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):  # up to Li_11 (N_x=10 box integrals)
        ref = torch.tensor(
            [float(mp.polylog(n, -mp.e ** float(t))) for t in z], dtype=torch.float64
        )
        got = polylog_neg_exp(n, z)
        rel = ((got - ref).abs() / ref.abs().clamp(min=1e-300)).max()
        assert float(rel) < 5e-15, (n, float(rel))
    # Consistency of the two Li2 routes: A(z) = -Li2(-e^z).
    d = (softplus_antiderivative(z) + polylog_neg_exp(2, z)).abs().max()
    assert float(d) < 1e-13


def test_integrate_box_matches_dblquad():
    bm = _make_model(seed=2034)
    l, u = [-0.9, -0.4], [1.3, 0.8]
    I = bm.integrate_box(l, u).detach()[0, 0].item()

    def f(y, x):
        with torch.no_grad():
            return float(bm(torch.tensor([[x, y]], dtype=torch.float64))[0, 0])

    ref, _ = dblquad(f, l[0], u[0], l[1], u[1], epsabs=1e-11, epsrel=1e-11)
    assert abs(I - ref) <= 1e-9 * max(abs(ref), 1.0)


def test_integrate_box_1d_matches_integrate_dim():
    bm = _make_model(nx=1, seed=2035)
    I_box = bm.integrate_box([-0.7], [1.9]).detach()[0, 0].item()
    I_dim = bm.integrate_dim(torch.zeros(1, 1, dtype=torch.float64), 0, -0.7, 1.9)
    assert abs(I_box - float(I_dim.detach()[0, 0])) <= 1e-12 * max(abs(I_box), 1.0)


def test_integrate_box_partially_degenerate_axis():
    nx, segments = 3, 5
    bm = _make_model(nx=nx, segments=segments, seed=2036)
    W = bm.seg_width
    with torch.no_grad():
        bm.K_fit.view(segments, 1, nx, W)[:, :, 1, :] = 0.0
    # Guard against TSOP layout changes: the surgery must make the model
    # exactly invariant along axis 1.
    x = torch.randn(4, nx, dtype=torch.float64)
    x_shift = x.clone()
    x_shift[:, 1] += 2.5
    with torch.no_grad():
        assert float((bm(x) - bm(x_shift)).abs().max()) == 0.0

    l, u = [-0.6, -0.5, -0.8], [1.1, 0.9, 1.2]
    I = bm.integrate_box(l, u).detach()[0, 0].item()

    def f(z, x0):
        with torch.no_grad():
            return float(bm(torch.tensor([[x0, 0.0, z]], dtype=torch.float64))[0, 0])

    ref, _ = dblquad(f, l[0], u[0], l[2], u[2], epsabs=1e-11, epsrel=1e-11)
    ref *= u[1] - l[1]
    assert abs(I - ref) <= 1e-9 * max(abs(ref), 1.0)


def test_integrate_dim_degenerate_zero_slope():
    # With K == 0 every segment is constant, exercising the |alpha| <= eps
    # fallback; the integral must equal value * width exactly.
    bm = _make_model(seed=2033)
    with torch.no_grad():
        bm.K_fit.zero_()
    x0 = torch.randn(2, 2, dtype=torch.float64)
    lo, hi = -0.7, 1.9
    with torch.no_grad():
        val = bm(x0)[:, 0]
    I = bm.integrate_dim(x0, 0, lo, hi).detach()[:, 0]
    expected = val * (hi - lo)
    assert float((I - expected).abs().max()) < 1e-12
