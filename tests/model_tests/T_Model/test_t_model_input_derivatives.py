# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# test_t_model_input_derivatives.py
import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

def _mk_model(Nx,O,S,device="cpu"):
    kw = dict(model_base_name="T_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    return net, net.base_model

def _autograd_grad(bm, x):
    x = x.detach().clone().requires_grad_(True)
    f = bm(x)                                # [B, 1] (O==1)
    B, Nx = x.shape
    G = torch.empty(B, Nx, dtype=x.dtype, device=x.device)
    for b in range(B):
        gb, = torch.autograd.grad(f[b,0], x, retain_graph=True)
        G[b] = gb[b]
    return G

def _autograd_hessian(bm, x):
    x = x.detach().clone().requires_grad_(True)
    f = bm(x)                                # [B, 1]
    B, Nx = x.shape
    H = torch.empty(B, Nx, Nx, dtype=x.dtype, device=x.device)
    for b in range(B):
        gb, = torch.autograd.grad(f[b,0], x, create_graph=True, retain_graph=True)
        for i in range(Nx):
            dgi, = torch.autograd.grad(gb[b, i], x, retain_graph=True)
            H[b, i] = dgi[b]
    return H

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_input_grad_matches_autograd(Nx, O, S, B):
    torch.manual_seed(0)
    _, bm = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    g_an = bm.grad(x).squeeze(1)             # [B, Nx]
    g_ag = _autograd_grad(bm, x)             # [B, Nx]
    assert g_an.shape == (B, Nx)
    assert torch.allclose(g_an, g_ag, atol=1e-10, rtol=1e-10), \
        (f"grad mismatch: max|Δ|={float((g_an-g_ag).abs().max())}")

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_input_hessian_matches_autograd(Nx, O, S, B):
    torch.manual_seed(1)
    _, bm = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    H_an = bm.grad_grad(x).squeeze(1)        # [B, Nx, Nx]
    H_ag = _autograd_hessian(bm, x)          # [B, Nx, Nx]
    assert H_an.shape == (B, Nx, Nx)
    diff = (H_an - H_ag).abs().max()
    assert torch.allclose(H_an, H_ag, atol=5e-10, rtol=1e-10), \
        (f"hessian mismatch: max|Δ|={float(diff)}")
