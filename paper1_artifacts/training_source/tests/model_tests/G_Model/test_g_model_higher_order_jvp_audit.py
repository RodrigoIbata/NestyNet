# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_g_model_higher_order_jvp_audit.py
#
# Column-space audits for higher-order JVPs in G_Model:
#   - grad_analytic_jvp_from_cache          : (∂_θ grad) · v
#   - grad_grad_analytic_jvp_from_cache     : (∂_θ Hessian) · v
#   - grad_grad_trace_analytic_jvp_from_cache : (∂_θ tr Hessian) · v
#
# We avoid brittle direct equalities by checking that contracted scalars
# produced by the analytic JVPs lie in the column space of the true autograd
# Jacobians. To improve numerical stability, we:
#   * use an SVD-based projector residual instead of an explicit pseudo-inverse
#   * row-whiten G and l before projection
#   * symmetrize W in Hessian audits to suppress antisymmetric numerical noise

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

# ----------------------- helpers -----------------------

def _mk_model(Nx, O, S, device="cpu"):
    kw = dict(model_base_name="G_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    return net, net.base_model, torch.arange(net.base_model.num_segments)

def _build_bm_cache(bm, x, segments):
    with torch.no_grad():
        f = bm(x)
    return bm.build_cache((x, f), segments)

def _flatten_tsop(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    K = cache["K"]                               # (O,Nx,W) or (O,Nx,W,S)
    O, Nx, W = K.shape[0], K.shape[1], K.shape[2]
    S = K.shape[3] if K.dim() == 4 else 1
    Pseg = W + W + W * Nx
    Ptot = O * (S * (W + W + W * Nx))
    return O, Nx, S, Pseg, Ptot

def _row_whiten(G: torch.Tensor, l: torch.Tensor):
    norms = G.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Gw = G / norms
    lw = l / norms.squeeze(1)
    return Gw, lw

def _projection_residual(G: torch.Tensor, l: torch.Tensor, *, whiten=True, rank_tol_scale=10.0):
    if whiten:
        G, l = _row_whiten(G, l)
    # Compute projector onto Range(G) via SVD
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    eps = torch.finfo(G.dtype).eps
    tol = S.max() * max(G.shape) * eps * rank_tol_scale
    rnk = int((S > tol).sum().item())
    if rnk == 0:
        return l  # degenerate: everything is residual
    Ur = U[:, :rnk]
    l_proj = Ur @ (Ur.transpose(0, 1) @ l)
    return l - l_proj

# ----------------------- tests -----------------------

# 1) Gradient map JVP: (∂_θ grad)·v, contracted against V ∈ R^{B×O×Nx}

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_jvp_columnspace_membership(Nx, O, S, B):
    torch.manual_seed(0)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx); cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg) if O == 1 else v.view(O, S * Pseg)

    Jv = bm.grad_analytic_jvp_from_cache(cache, v_api)  # (B,O,Nx) or (B,Nx)
    if Jv.dim() == 2: Jv = Jv.unsqueeze(1)

    # Precompute autograd gradient map Jx once
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    rows = [torch.autograd.grad(f[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            for i in range(O)]
    Jx = torch.stack(rows, dim=1)  # (B,O,Nx)

    ps = list(bm.parameters())
    BO = B * O
    m = max(2 * BO, BO + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        V = torch.randn_like(Jv).detach()
        l = (V * Jv).sum(); l_vals.append(l.detach())
        s = (V * Jx).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_tsop(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0); l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Grad-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 2) Hessian map JVP: (∂_θ H)·v, H ∈ R^{B×O×Nx×Nx}, contract vs symmetric W

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_jvp_columnspace_membership(Nx, O, S, B):
    torch.manual_seed(1)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx); cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg) if O == 1 else v.view(O, S * Pseg)
    Hv = bm.grad_grad_analytic_jvp_from_cache(cache, v_api)  # (B,O,Nx,Nx) or (B,Nx,Nx)
    if Hv.dim() == 3: Hv = Hv.unsqueeze(1)

    # Precompute Hessian columns H[:,o,:,j]
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    g_rows = [torch.autograd.grad(f[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
              for i in range(O)]
    Gx = torch.stack(g_rows, dim=1)  # (B,O,Nx)

    hv_cols = [[None for _ in range(Nx)] for _ in range(O)]  # (o, j) -> (B,Nx)
    for o in range(O):
        for j in range(Nx):
            hv_cols[o][j] = torch.autograd.grad(Gx[:, o, j].sum(), x_req, create_graph=True, retain_graph=True)[0]

    ps = list(bm.parameters())
    BON2 = B * O * Nx
    m = max(2 * BON2, BON2 + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        W = torch.randn_like(Hv).detach()
        W = 0.5 * (W + W.transpose(-1, -2))  # symmetrize over last two dims
        l = (W * Hv).sum(); l_vals.append(l.detach())

        s = 0.0
        for o in range(O):
            for j in range(Nx):
                s = s + (W[:, o, :, j] * hv_cols[o][j]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_tsop(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0); l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 2e-7 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 2b) Single-output variant for Hessian JVP

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_jvp_single_output_columnspace(Nx, O, S, B):
    torch.manual_seed(2)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx); cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    o = 0
    v_o = torch.randn(S * Pseg, dtype=x.dtype)
    Hv_o = bm.grad_grad_analytic_jvp_from_cache(cache, v_o, out_dim=o)  # (B,Nx,Nx)

    # Precompute Hessian columns H[:,o,:,j]
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    g_o = torch.autograd.grad(f[:, o].sum(), x_req, create_graph=True, retain_graph=True)[0]
    hv_cols = [torch.autograd.grad(g_o[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
               for j in range(Nx)]

    ps = list(bm.parameters())
    BN2 = B * Nx
    m = max(2 * BN2, BN2 + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        W = torch.randn_like(Hv_o).detach()
        W = 0.5 * (W + W.transpose(-1, -2))  # symmetrize
        l = (W * Hv_o).sum(); l_vals.append(l.detach())

        s = 0.0
        for j in range(Nx):
            s = s + (W[:, :, j] * hv_cols[j]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_tsop(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0); l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 2e-7 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-JVP (single-output) column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 3) Hessian-trace (Laplacian) JVP: (∂_θ tr H)·v -> (B,O) or (B,)

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_trace_jvp_columnspace_membership(Nx, O, S, B):
    torch.manual_seed(3)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx); cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg) if O == 1 else v.view(O, S * Pseg)
    tv = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_api)  # (B,O) or (B,)
    if tv.dim() == 1: tv = tv.unsqueeze(-1)

    # Precompute Laplacian via second backward on diag entries
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    g_rows = [torch.autograd.grad(f[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
              for i in range(O)]
    Gx = torch.stack(g_rows, dim=1)  # (B,O,Nx)

    Hdiag = [[None for _ in range(Nx)] for _ in range(O)]  # (o,i) -> (B,)
    for o in range(O):
        for i in range(Nx):
            hv_i = torch.autograd.grad(Gx[:, o, i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            Hdiag[o][i] = hv_i[:, i]  # pick diagonal

    ps = list(bm.parameters())
    BO = B * O
    m = max(2 * BO, BO + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        A = torch.randn_like(tv).detach()
        l = (A * tv).sum(); l_vals.append(l.detach())

        s = 0.0
        for o in range(O):
            for i in range(Nx):
                s = s + (A[:, o] * Hdiag[o][i]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_tsop(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0); l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-trace-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 3b) Single-output variant for Hessian-trace JVP

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_trace_jvp_single_output_columnspace(Nx, O, S, B):
    torch.manual_seed(4)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx); cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    o = 0
    v_o = torch.randn(S * Pseg, dtype=x.dtype)
    tv_o = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_o, out_dim=o)  # (B,)

    # Precompute Laplacian diag terms for output o
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    g_o = torch.autograd.grad(f[:, o].sum(), x_req, create_graph=True, retain_graph=True)[0]
    Hdiag = []
    for i in range(Nx):
        hv_i = torch.autograd.grad(g_o[:, i].sum(), x_req, create_graph=True, retain_graph=True)[0]
        Hdiag.append(hv_i[:, i])  # (B,)

    ps = list(bm.parameters())
    Bm = max(2 * B, B + 1)
    G_rows, l_vals = [], []

    for k in range(Bm):
        alpha = torch.randn_like(tv_o).detach()
        l = (alpha * tv_o).sum(); l_vals.append(l.detach())
        s = 0.0
        for i in range(Nx):
            s = s + (alpha * Hdiag[i]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < Bm - 1))
        r = _flatten_tsop(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0); l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-trace-JVP (single-output) column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"
