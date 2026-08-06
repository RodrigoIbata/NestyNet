# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.optimizer.gauss_newton_ops import ExplicitJTJ


class _TinyDenseFallbackModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(
            torch.tensor([0.4, -0.2, 1.3], dtype=torch.float64)
        )

    def forward(self, x):
        a, b, c = self.theta
        z = x[:, 0]
        return (a * z + b * z * z + c).unsqueeze(-1)


def test_explicit_jtj_uses_forward_columns_when_residual_count_exceeds_params(monkeypatch):
    model = _TinyDenseFallbackModel()
    x = torch.linspace(-2.0, 2.0, 64, dtype=torch.float64).unsqueeze(-1)
    y = torch.zeros_like(x)
    cache = {
        "x": x,
        "y": y,
        "SegmentedModel": False,
        "S": 1,
        "Pseg": 3,
    }

    def residual_fn(_p, model_fn, data, track_grad=False):
        xb, yb = data
        return yb - model_fn(xb)

    def _fail_jacrev(*_args, **_kwargs):
        raise AssertionError("jacrev should not be used for R >> P dense fallback")

    monkeypatch.setattr(torch.func, "jacrev", _fail_jacrev)

    op = ExplicitJTJ(cache, model, residual_fn, out_dim=0, size_ok=True)
    H = op.dense()

    z = x[:, 0]
    J = -torch.stack([z, z * z, torch.ones_like(z)], dim=1)
    expected = J.T @ J

    assert torch.allclose(H, expected, rtol=1e-10, atol=1e-10)
    assert torch.allclose(op.diag(), torch.diag(expected), rtol=1e-10, atol=1e-10)
