# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""ChartedModel chain-ruled derivatives must match autograd to near machine
precision, for identity, circle, and product charts."""

import numpy as np
import pytest
import torch

from nestynet import nets
from nestynet.charts import (
    ChainChart,
    ChartedModel,
    CircleChart,
    IdentityChart,
    ProductChart,
    WarpChart,
)
from nestynet.default_setup import initialize_environment


def _make_model(n_in: int, segments: int = 6):
    initialize_environment(0)
    dev = torch.device("cpu")
    return (
        nets.NestyNet_Model("G_Model", 1, n_in, segments, 0.1, torch.float64, dev)
        .to(dev)
        .to(torch.float64)
    )


def _autograd_grad(cm, X):
    Xg = X.clone().requires_grad_(True)
    y = cm(Xg).sum()
    return torch.autograd.grad(y, Xg, create_graph=True)[0]


def _autograd_grad_grad(cm, X):
    rows = []
    for i in range(X.shape[0]):
        xi = X[i : i + 1].clone().requires_grad_(True)
        h = torch.autograd.functional.hessian(lambda z: cm(z).sum(), xi)
        rows.append(h.reshape(X.shape[1], X.shape[1]))
    return torch.stack(rows, dim=0)


CHARTS = {
    "identity": lambda: IdentityChart(center=[0.3], scale=[1.7]),
    "circle": lambda: CircleChart(omega=2.3, x0=0.4),
    "product": lambda: ProductChart(
        [CircleChart(omega=2.3, x0=0.4), CircleChart(omega=0.9, x0=0.4)]
    ),
    "warp": lambda: WarpChart(t0=-2.0),
    "chain": lambda: ChainChart(CircleChart(omega=1.3, x0=0.1), WarpChart(t0=-2.0)),
}


@pytest.mark.parametrize("name", sorted(CHARTS))
def test_grad_matches_autograd(name):
    chart = CHARTS[name]()
    cm = ChartedModel(chart, _make_model(chart.n_out))
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64).unsqueeze(1)
    g = cm.grad(X).squeeze(1)
    ag = _autograd_grad(cm, X).detach()
    assert torch.allclose(g, ag, atol=1e-11, rtol=1e-9), (
        f"{name}: max diff {(g - ag).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("name", sorted(CHARTS))
def test_grad_grad_matches_autograd(name):
    chart = CHARTS[name]()
    cm = ChartedModel(chart, _make_model(chart.n_out))
    X = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64).unsqueeze(1)
    H = cm.grad_grad(X).squeeze(1)
    aH = _autograd_grad_grad(cm, X)
    assert torch.allclose(H, aH, atol=1e-10, rtol=1e-8), (
        f"{name}: max diff {(H - aH).abs().max().item():.3e}"
    )


def test_circle_param_derivative_finite_difference():
    chart = CircleChart(omega=1.7, x0=0.2)
    X = torch.linspace(-1.0, 1.0, 11, dtype=torch.float64).unsqueeze(1)
    analytic = chart.d_dparam(X, "omega")
    eps = 1e-7
    hi = CircleChart(omega=1.7 + eps, x0=0.2)
    lo = CircleChart(omega=1.7 - eps, x0=0.2)
    fd = (hi.build(X) - lo.build(X)) / (2 * eps)
    assert torch.allclose(analytic, fd, atol=1e-7)


def test_product_chart_param_routing():
    p = ProductChart([CircleChart(omega=1.0), CircleChart(omega=2.0)])
    assert p.param_names == ("0.omega", "1.omega")
    p.set_param("1.omega", 5.0)
    assert p.get_param("1.omega") == 5.0
    assert p.get_param("0.omega") == 1.0
    X = torch.linspace(-1, 1, 4, dtype=torch.float64).unsqueeze(1)
    d = p.d_dparam(X, "1.omega")
    assert np.allclose(d[:, :2].numpy(), 0.0)  # first circle block untouched
    assert not np.allclose(d[:, 2:].numpy(), 0.0)
