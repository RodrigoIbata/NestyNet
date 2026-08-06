# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# test_p_time_model_input_derivatives.py
import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED = 42
TIME_BASIS = 2

def _mk_model(Nx, O, S, device="cpu"):
    bm = P_Time_Model(
        Nout_size=O,
        Nx_size=Nx,
        num_segments=S,
        model_scale=1.0,
        dtype=torch.float64,
        device=device,
        seg_width=Nx,
        time_basis_dim=TIME_BASIS,
        t_center=0.0,
        t_scale=1.0,
    )
    return bm

def _autograd_grad(bm, x, t):
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    f = bm(x, t)                             # [B, 1] (O==1)
    B, Nx = x.shape
    G = torch.empty(B, Nx, dtype=x.dtype, device=x.device)
    for b in range(B):
        gb, = torch.autograd.grad(f[b,0], x, retain_graph=True)
        G[b] = gb[b]
    return G

def _autograd_hessian(bm, x, t):
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    f = bm(x, t)                             # [B, 1]
    B, Nx = x.shape
    H = torch.empty(B, Nx, Nx, dtype=x.dtype, device=x.device)
    for b in range(B):
        gb, = torch.autograd.grad(f[b,0], x, create_graph=True, retain_graph=True)
        for i in range(Nx):
            dgi, = torch.autograd.grad(gb[b, i], x, retain_graph=True)
            H[b, i] = dgi[b]
    return H

def _autograd_tgrad(bm, x, t):
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    f = bm(x, t)                             # [B, 1]
    B = x.shape[0]
    Gt = torch.empty(B, dtype=x.dtype, device=x.device)
    for b in range(B):
        gt, = torch.autograd.grad(f[b,0], t, retain_graph=True)
        Gt[b] = gt[b]
    return Gt

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_input_grad_matches_autograd(Nx, O, S, B):
    torch.manual_seed(SEED)
    bm = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    g_an = bm.grad(x, t).squeeze(1)          # [B, Nx]
    g_ag = _autograd_grad(bm, x, t)          # [B, Nx]
    assert g_an.shape == (B, Nx)
    assert torch.allclose(g_an, g_ag, atol=1e-10, rtol=1e-10), \
        (f"grad mismatch: max|Δ|={float((g_an-g_ag).abs().max())}")

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_input_hessian_matches_autograd(Nx, O, S, B):
    torch.manual_seed(SEED + 1)
    bm = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    H_an = bm.grad_grad(x, t).squeeze(1)     # [B, Nx, Nx]
    H_ag = _autograd_hessian(bm, x, t)       # [B, Nx, Nx]
    assert H_an.shape == (B, Nx, Nx)
    diff = (H_an - H_ag).abs().max()
    assert torch.allclose(H_an, H_ag, atol=5e-10, rtol=1e-10), \
        (f"hessian mismatch: max|Δ|={float(diff)}")

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_time_gradient_matches_autograd(Nx, O, S, B):
    torch.manual_seed(SEED + 2)
    bm = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)

    if hasattr(bm, 'tgrad'):
        gt_an = bm.tgrad(x, t).squeeze(1)    # [B]
        gt_ag = _autograd_tgrad(bm, x, t)    # [B]
        assert gt_an.shape == (B,)
        assert torch.allclose(gt_an, gt_ag, atol=1e-10, rtol=1e-10), \
            (f"tgrad mismatch: max|Δ|={float((gt_an-gt_ag).abs().max())}")
