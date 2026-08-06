# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_p_time_model_higher_order_jvp_audit.py
#
# Column-space audits for higher-order JVPs in P_Time_Model:
#   - grad_analytic_jvp_from_cache          : (∂_θ grad_x f) · v
#   - grad_grad_analytic_jvp_from_cache     : (∂_θ Hessian_x f) · v
#   - grad_grad_trace_analytic_jvp_from_cache : (∂_θ tr Hessian_x f) · v   (skips if absent)
#
# Strategy: same as G_Model audits
#   * compute contracted scalars l = <test_tensor, analytic_JVP>
#   * build autograd Jacobian rows for the corresponding functional
#   * check l ∈ colspan(G) via SVD projector residual (with row-whitening)

import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED = 42
TIME_BASIS = 2

# ----------------------- helpers -----------------------

def _mk_model(Nx, S, device="cpu"):
    O = 1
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
    # P_Time_Model requires all segments
    seg = torch.arange(bm.num_segments)
    return bm, seg, O

def _build_bm_cache(bm, x, t, segments):
    with torch.no_grad():
        f = bm(x, t)
    return bm.build_cache((x, t, f), segments)

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    O = cache["O"]                # 1 for P_Time_Model
    Nx = cache["Nx"]
    S  = cache["S"]
    Pseg = cache["Pseg"]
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
    torch.manual_seed(SEED)
    bm, seg, O = _mk_model(Nx, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)  # O==1

    Jv = bm.grad_analytic_jvp_from_cache(cache, v_api)  # (B,1,Nx) or (B,Nx)
    if Jv.dim() == 2: Jv = Jv.unsqueeze(1)              # ensure (B,1,Nx)

    # Autograd gradient map Jx: Jx[b,0,:] = ∂f_b/∂x
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)                  # (B,1)
    Jx = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]
    Jx = Jx.unsqueeze(1)                  # (B,1,Nx)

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
    torch.manual_seed(SEED + 1)
    bm, seg, O = _mk_model(Nx, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)
    Hv = bm.grad_grad_analytic_jvp_from_cache(cache, v_api)  # (B,1,Nx,Nx) or (B,Nx,Nx)
    if Hv.dim() == 3: Hv = Hv.unsqueeze(1)

    # Build Hessian columns via autograd: Hcol_j = ∂/∂x (∂f/∂x_j)
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)                         # (B,1)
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
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Hessian-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"

# 3) Trace-Hessian JVP: (∂_θ tr H)·v, contract vs a ∈ R^{B}

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_jvp_columnspace_membership(Nx, S, B):
    torch.manual_seed(SEED + 2)
    bm, seg, O = _mk_model(Nx, S)
    if not hasattr(bm, "grad_grad_trace_analytic_jvp_from_cache"):
        pytest.skip("grad_grad_trace_analytic_jvp_from_cache not implemented for P_Time_Model")

    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)
    tr_Jv = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_api)  # (B,1) or (B,)
    if tr_Jv.dim() == 2: tr_Jv = tr_Jv.squeeze(1)                     # ensure (B,)

    # Autograd trace of Hessian
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)                         # (B,1)
    g = torch.autograd.grad(f[:, 0].sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    tr_H = torch.stack([torch.autograd.grad(g[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0][:, j]
                        for j in range(Nx)], dim=1).sum(dim=1)  # (B,)

    ps = list(bm.parameters())
    m = max(2 * B, B + 1)
    G_rows, l_vals = [], []

    for k in range(m):
        a = torch.randn(B, dtype=x.dtype)
        l = (a * tr_Jv).sum(); l_vals.append(l.detach())

        s = (a * tr_H).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True, retain_graph=(k < m - 1))
        r = _flatten_params(ps, grads); G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)
    l = torch.stack(l_vals, dim=0)
    resid = _projection_residual(G, l, whiten=True)
    thresh = 5e-8 * (1.0 + float(l.abs().max()))
    assert resid.abs().max() <= thresh, \
        f"Trace-Hessian-JVP column-space residual too large: max|r|={float(resid.abs().max())}, ||l||∞={float(l.abs().max())}"
