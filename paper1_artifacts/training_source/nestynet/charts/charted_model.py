# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""A NestyNet model composed with an input chart, differentiable in raw
coordinates.

``ChartedModel`` wraps (chart, model) and exposes ``forward``/``grad``/
``grad_grad`` with respect to the RAW inputs by analytic chain rule through
the chart, so downstream consumers of analytic derivatives never need to
know a chart exists.

Chain rule, with u = phi(x), J = dphi/dx, K = d2phi/dx2:
  df/dx_i      = sum_o f_o J_{oi}
  d2f/dx_i dx_j = sum_{op} f_{op} J_{oi} J_{pj} + sum_o f_o K_{oij}
"""

from __future__ import annotations

import torch
from torch import nn

from .chart import Chart


class ChartedModel(nn.Module):
    """Composition model(chart(x)) with raw-coordinate analytic derivatives."""

    def __init__(self, chart: Chart, model: nn.Module):
        super().__init__()
        self.chart = chart
        self.model = model

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.model(self.chart.build(X))

    def grad(self, X: torch.Tensor) -> torch.Tensor:
        """d(output)/d(raw input): (N, Ny, n_in)."""
        u = self.chart.build(X)
        J = self.chart.d_dx(X)
        g = self.model.base_model.grad(u)  # (N, Ny, n_out)
        return torch.einsum("nyo,noi->nyi", g, J)

    def grad_grad(self, X: torch.Tensor) -> torch.Tensor:
        """d2(output)/d(raw input)2: (N, Ny, n_in, n_in)."""
        u = self.chart.build(X)
        J = self.chart.d_dx(X)
        K = self.chart.d2_dx2(X)
        g = self.model.base_model.grad(u)
        H = self.model.base_model.grad_grad(u)  # (N, Ny, n_out, n_out)
        term1 = torch.einsum("nyop,noi,npj->nyij", H, J, J)
        term2 = torch.einsum("nyo,noij->nyij", g, K)
        return term1 + term2
