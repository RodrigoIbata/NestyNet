# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nestynet.adaptors.sindy_adaptors import (
    AnalyticSINDy,
    Constant,
    GatedSINDy,
    Identity,
    Power,
    Sin,
)

torch.set_default_dtype(torch.float64)


# --- minimal upstream provider (LAProvider-style) ---------------------------------
class IdentityProvider(torch.nn.Module):
    O = 1
    def forward(self, x): return x
    def build_cache(self, data, **kw):
        x, y = data
        return dict(f=x, Pseg=0, S=1, O=1, x=x, y=y)
    def num_parameters(self): return 0
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        B, d = cache["f"].shape
        v = v.view(-1)
        if v.numel() == 0: return torch.zeros(B, d, dtype=cache["f"].dtype, device=cache["f"].device)
        return v[:d].view(1,d).expand(B,-1)
    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return torch.empty(0, device=cache["f"].device, dtype=cache["f"].dtype)
    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return torch.empty(0, device=cache["f"].device, dtype=cache["f"].dtype)
    def blocks(self,*_,**__):
        yield dict(global_map=torch.empty(0, dtype=torch.long),
                   analytic_map=torch.empty(0, dtype=torch.long),
                   dimension_map=None, weight=1.0)

def _param_count(m): return sum(p.numel() for p in m.parameters())

def _make_model(kind: str, nested: bool, O: int):
    up0 = IdentityProvider()
    if nested:
        up1 = AnalyticSINDy(up0, [Identity(), Power(2)], n_outputs=2)
        with torch.no_grad(): up1.c.normal_(0, 0.2)
        upstream = up1
    else:
        upstream = up0
    lib2 = [Identity(), Sin(), Constant()]
    if kind == "analytic":
        model = AnalyticSINDy(upstream, lib2, n_outputs=O)
    elif kind == "gated_sigmoid":
        model = GatedSINDy(upstream, lib2, n_outputs=O, gate="sigmoid", tau_init=2.0)
    elif kind == "gated_softmax":
        model = GatedSINDy(upstream, lib2, n_outputs=O, gate="softmax", tau_init=2.0)
    else:
        raise ValueError(kind)
    with torch.no_grad():
        if hasattr(model, "c"): model.c.normal_(0, 0.2)
    return model

@pytest.mark.parametrize("kind", ["analytic","gated_sigmoid","gated_softmax"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("O", [1, 2])
def test_adjoint_forward_semantics(kind, nested, O):
    torch.manual_seed(123)
    B = 257
    x = torch.linspace(-2, 2, B).unsqueeze(1)
    y = torch.zeros(B, O)
    dl = DataLoader(TensorDataset(x, y), batch_size=B, shuffle=False)
    data = next(iter(dl))
    model = _make_model(kind, nested, O)

    cache = model.build_cache(data)
    P = _param_count(model)
    v = torch.randn(P, dtype=torch.float64)
    w = torch.randn(B, O, dtype=torch.float64)

    Jv = model.analytic_jvp_from_cache(cache, v)
    JTw = model.analytic_vjp_from_cache(cache, w)

    lhs = (Jv.view(B, -1) * w.view(B, -1)).sum()
    rhs = (v * JTw).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-8, atol=1e-9)

    # per-output slice tests
    for k in range(O):
        wk = torch.randn(B, dtype=torch.float64)
        Jv_k = model.analytic_jvp_from_cache(cache, v, out_dim=k)
        JT_wk = model.analytic_vjp_from_cache(cache, wk, out_dim=k)
        lhs_k = (Jv_k * wk).sum()
        rhs_k = (v * JT_wk).sum()
        assert torch.allclose(lhs_k, rhs_k, rtol=1e-8, atol=1e-9)

@pytest.mark.parametrize("kind", ["analytic","gated_sigmoid","gated_softmax"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("O", [1, 2])
def test_adjoint_residual_semantics(kind, nested, O):
    torch.manual_seed(321)
    B = 193
    x = torch.linspace(-1.5, 1.7, B).unsqueeze(1)
    y = torch.zeros(B, O)
    dl = DataLoader(TensorDataset(x, y), batch_size=B, shuffle=False)
    data = next(iter(dl))
    model = _make_model(kind, nested, O)

    cache = model.build_cache(data)
    P = _param_count(model)
    v = torch.randn(P, dtype=torch.float64)
    w = torch.randn(B, O, dtype=torch.float64)

    # LAProvider semantics: jvp/vjp carry a minus compared to analytic_*.
    Jv = model.jvp(cache, v)         # shape (B,) or (B,O)
    JTw = model.vjp(cache, w)        # shape (P,)

    lhs = (Jv.view(B, -1) * w.view(B, -1)).sum()
    rhs = (v * JTw).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-8, atol=1e-9)

    for k in range(O):
        wk = torch.randn(B, dtype=torch.float64)
        Jv_k = model.jvp(cache, v, out_dim=k)
        JT_wk = model.vjp(cache, wk, out_dim=k)
        lhs_k = (Jv_k * wk).sum()
        rhs_k = (v * JT_wk).sum()
        assert torch.allclose(lhs_k, rhs_k, rtol=1e-8, atol=1e-9)
