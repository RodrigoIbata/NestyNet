# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_t_model_higher_order_jvp_audit.py
#
# Column-space audits for higher-order JVPs in T_Model:
#   - grad_analytic_jvp_from_cache          : (∂_θ grad_x f) · v
#   - grad_grad_analytic_jvp_from_cache     : (∂_θ Hessian_x f) · v
#   - grad_grad_trace_analytic_jvp_from_cache : (∂_θ tr Hessian_x f) · v   (skips if absent)
#
# Strategy: same as your G_Model audits
#   * compute contracted scalars l = <test_tensor, analytic_JVP>
#   * build autograd Jacobian rows for the corresponding functional
#   * check l ∈ colspan(G) via SVD projector residual (with row-whitening)

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

# ----------------------- helpers -----------------------

def _mk_model(Nx, S, device="cpu"):
    O = 1
    kw = dict(model_base_name="T_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    return net, net.base_model, torch.arange(net.base_model.num_segments), O

def _build_bm_cache(bm, x, segments):
    with torch.no_grad():
        f = bm(x)
    return bm.build_cache((x, f), segments)

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    O = cache["O"]                # 1 for T_Model
    Nx = cache["Nx"]
    S  = cache["S"]
    Pseg = cache["Pseg"]          # 1 + Nx + Lt + 1 for T_Model
    Ptot = O * S * Pseg
    return O, Nx, S, Pseg, Ptot

def _row_whiten(G: torch.Tensor, l: torch.Tensor):
    norms = G.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Gw = G / norms
    lw = l / norms.squeeze(1)
    return Gw, lw

def _projection_residual(G: torch.Tensor, l: torch.Tensor, *, whiten=True, rank_tol_scale=10.0):
    if whiten:
        G, l = _row_whiten(G, l)
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    eps = torch.finfo(G.dtype).eps
    tol = S.max() * max(G.shape) * eps * rank_tol_scale
    rnk = int((S > tol).sum().item())
    if rnk == 0:  # degenerate: nothing to project onto
        return l
    Ur = U[:, :rnk]
    l_proj = Ur @ (Ur.transpose(0, 1) @ l)
    return l - l_proj

# ----------------------- tests -----------------------

# 1) Gradient map JVP: (∂_θ ∇_x f)·v, contracted against V ∈ R^{B×1×Nx}

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_jvp_columnspace_membership(Nx, S, B):
    torch.manual_seed(0)
    _, bm, seg, O = _mk_model(Nx, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)  # O==1

    Jv = bm.grad_analytic_jvp_from_cache(cache, v_api)  # (B,1,Nx) or (B,Nx)
    if Jv.dim() == 2: Jv = Jv.unsqueeze(1)              # ensure (B,1,Nx)

    # Autograd gradient map Jx: Jx[b,0,:] = ∂f_b/∂x
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)                     # (B,1)
    Jx = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]
    Jx = Jx.unsqueeze(1)              # (B,1,Nx)

    ps = list(bm.parameters())
    BO = B * O
    m = max(2 * BO, BO + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        V = torch.randn_like(Jv).detach()
        l = (V * Jv).sum(); l_vals.append(l.detach())

        s = (V * Jx).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_params(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)
    l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Grad-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 2) Hessian map JVP: (∂_θ H_x)·v, H ∈ R^{B×1×Nx×Nx}, contract vs symmetric W

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_jvp_columnspace_membership(Nx, S, B):
    torch.manual_seed(1)
    _, bm, seg, O = _mk_model(Nx, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)
    Hv = bm.grad_grad_analytic_jvp_from_cache(cache, v_api)  # (B,1,Nx,Nx) or (B,Nx,Nx)
    if Hv.dim() == 3: Hv = Hv.unsqueeze(1)

    # Build Hessian columns via autograd: Hcol_j = ∂/∂x (∂f/∂x_j)
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)                            # (B,1)
    g = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    hv_cols = [torch.autograd.grad(g[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
               for j in range(Nx)]  # each (B,Nx)

    ps = list(bm.parameters())
    BN2 = B * Nx
    m = max(2 * BN2, BN2 + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        W = torch.randn_like(Hv).detach()
        W = 0.5 * (W + W.transpose(-1, -2))   # symmetrize over last two dims
        l = (W * Hv).sum(); l_vals.append(l.detach())

        s = 0.0
        for j in range(Nx):
            s = s + (W[:, 0, :, j] * hv_cols[j]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_params(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)
    l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 2e-7 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 2b) Single-output variant for Hessian JVP (tests out_dim=0 path)

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_jvp_single_output_columnspace(Nx, S, B):
    """
    For T_Model (O=1), this verifies that out_dim=0 produces consistent results.
    """
    torch.manual_seed(2)
    _, bm, seg, O = _mk_model(Nx, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    o = 0  # The first (and only) output
    v_o = torch.randn(S * Pseg, dtype=x.dtype)
    Hv_o = bm.grad_grad_analytic_jvp_from_cache(cache, v_o, out_dim=o)  # (B,Nx,Nx)

    # Precompute Hessian columns H[:,o,:,j] (for o=0, the only output)
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)  # (B,1)
    g_o = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]
    hv_cols = [torch.autograd.grad(g_o[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
               for j in range(Nx)]

    ps = list(bm.parameters())
    BN2 = B * Nx
    m = max(2 * BN2, BN2 + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        W = torch.randn_like(Hv_o).detach()
        W = 0.5 * (W + W.transpose(-1, -2))  # symmetrize
        l = (W * Hv_o).sum()
        l_vals.append(l.detach())

        s = 0.0
        for j in range(Nx):
            s = s + (W[:, :, j] * hv_cols[j]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_params(ps, grads)
        G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)
    l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 2e-7 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-JVP (single-output) column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 3) Hessian-trace JVP (Laplacian): (∂_θ tr H_x)·v -> (B,1) or (B,)
#     This test auto-skips if the T_Model method is not implemented.

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_trace_jvp_columnspace_membership(Nx, S, B):
    torch.manual_seed(2)
    _, bm, seg, O = _mk_model(Nx, S)
    if not hasattr(bm, "grad_grad_trace_analytic_jvp_from_cache"):
        pytest.skip("T_Model has no grad_grad_trace_analytic_jvp_from_cache yet")

    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)
    tv = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_api)  # (B,) or (B,1)
    if tv.dim() == 2: tv = tv.squeeze(-1)                          # (B,)

    # Autograd Laplacian: sum of H_ii; get via second backward on diag entries
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)                            # (B,1)
    g = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    Hdiag = []
    for i in range(Nx):
        hv_i = torch.autograd.grad(g[:, i].sum(), x_req, create_graph=True, retain_graph=True)[0]
        Hdiag.append(hv_i[:, i])  # (B,)

    ps = list(bm.parameters())
    BO = B * O
    m = max(2 * BO, BO + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        A = torch.randn(B, 1, dtype=x.dtype).detach()
        l = (A.squeeze(-1) * tv).sum(); l_vals.append(l.detach())

        s = 0.0
        for i in range(Nx):
            s = s + (A.squeeze(-1) * Hdiag[i]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_params(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)
    l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-trace-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 3b) Single-output variant for Hessian-trace JVP (tests out_dim=0 path)

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_trace_jvp_single_output_columnspace(Nx, S, B):
    """
    For T_Model (O=1), this verifies that out_dim=0 produces consistent results
    for the trace/Laplacian JVP.
    """
    torch.manual_seed(4)
    _, bm, seg, O = _mk_model(Nx, S)
    if not hasattr(bm, "grad_grad_trace_analytic_jvp_from_cache"):
        pytest.skip("T_Model has no grad_grad_trace_analytic_jvp_from_cache yet")

    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    o = 0  # The first (and only) output
    v_o = torch.randn(S * Pseg, dtype=x.dtype)
    tv_o = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_o, out_dim=o)  # (B,)

    # Precompute Laplacian diag terms for output o=0
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)  # (B,1)
    g_o = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]
    Hdiag = []
    for i in range(Nx):
        hv_i = torch.autograd.grad(g_o[:, i].sum(), x_req, create_graph=True, retain_graph=True)[0]
        Hdiag.append(hv_i[:, i])  # (B,)

    ps = list(bm.parameters())
    Bm = max(2 * B, B + 1)
    G_rows, l_vals = [], []

    for k in range(Bm):
        alpha = torch.randn_like(tv_o).detach()
        l = (alpha * tv_o).sum()
        l_vals.append(l.detach())
        s = 0.0
        for i in range(Nx):
            s = s + (alpha * Hdiag[i]).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < Bm - 1))
        r = _flatten_params(ps, grads)
        G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)
    l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-trace-JVP (single-output) column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"
