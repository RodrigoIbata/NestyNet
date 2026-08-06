# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_t_model_jvp_audit.py

# Proper autograd-vs-analytic audit for the *function-level* JVP of T_Model.
# For random contractions A_i over (B,O) we check that the scalars
#   l_i = <A_i , analytic_jvp_from_cache(cache, v)>
# are consistent with an autograd system
#   G u = l, where rows of G are r_i^T,  r_i = ∂(A_i·f)/∂θ   (TSOP-flattened).
#
# Existence of a solution u (small residual) proves analytic JVP ∈ colspan(J_θ),
# just like your passing parameter-JVP audit.

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

def _mk_model(Nx,O,S,device="cpu"):
    kw = dict(model_base_name="T_Model", model_scale=1.0,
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
    # T_Model cache has similar structure to P_Model
    O = cache["O"]
    Nx = cache["Nx"]
    S = cache["S"]
    Pseg = cache["Pseg"]
    Ptot = O * S * Pseg
    return O, Nx, S, Pseg, Ptot

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1,])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_func_jvp_columnspace_membership(Nx, O, S, B):
    torch.manual_seed(0)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Random parameter direction in the *public JVP API* shape
    v_ostp_flat = torch.randn(Ptot, dtype=x.dtype)
    v_api = v_ostp_flat.view(S * Pseg) if O == 1 else v_ostp_flat.view(O, S * Pseg)

    # Analytic JVP of the function: (B,O)  (or (B,) when O==1)
    Y_an = bm.analytic_jvp_from_cache(cache, v_api)
    if Y_an.dim() == 1: Y_an = Y_an.unsqueeze(-1)  # unify to (B,O)

    # Build an overdetermined autograd system G u = l
    ps = list(bm.parameters())
    BO = B * O
    m = max(2 * BO, BO + 1)  # a handful of random contractions
    G_rows, l_vals = [], []

    for _ in range(m):
        A = torch.randn(B, O, dtype=x.dtype)

        # Left-hand scalar via analytic JVP
        l = (A * Y_an).sum()
        l_vals.append(l.detach())

        # Autograd row: r = ∂(A·f)/∂θ (flattened TSOP)
        t = (A * bm(x)).sum()
        grads = torch.autograd.grad(t, ps, allow_unused=True)
        r = _flatten_tsop(ps, grads)
        G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)           # (m, Nθ)
    l = torch.stack(l_vals, dim=0)         # (m,)

    # Solve least-norm solution u* via pseudoinverse and check residual
    GGt = G @ G.t()
    z   = torch.linalg.pinv(GGt) @ l
    u_star = G.t() @ z
    resid = G @ u_star - l

    assert torch.allclose(resid, torch.zeros_like(resid), atol=1e-10, rtol=0.0), \
        (
            "Function-JVP autograd column-space check failed.\n"
            f"  max|residual| = {float(resid.abs().max())}\n"
            f"  ||l|| = {float(l.norm())},  shape G = {tuple(G.shape)}"
        )

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])  # T_Model is single-output
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_func_jvp_single_output_columnspace(Nx, O, S, B):
    torch.manual_seed(1)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)

    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    o = 0  # test the first (and only) output path
    v_o = torch.randn(S * Pseg, dtype=x.dtype)      # per-output direction
    yv_o = bm.analytic_jvp_from_cache(cache, v_o, out_dim=o)  # (B,1) for T_Model
    yv_o = yv_o.reshape(B)  # flatten to (B,)
    assert yv_o.shape == (B,)

    ps = list(bm.parameters())
    m = max(2 * B, B + 1)
    G_rows, l_vals = [], []

    for _ in range(m):
        alpha = torch.randn(B, dtype=x.dtype)
        l = (alpha * yv_o).sum()                    # scalar LHS
        l_vals.append(l.detach())

        # Autograd row uses A with support only on column 'o' (which is the only output)
        A = torch.zeros(B, O, dtype=x.dtype); A[:, o] = alpha
        t = (A * bm(x)).sum()
        grads = torch.autograd.grad(t, ps, allow_unused=True)
        r = _flatten_tsop(ps, grads)
        G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)    # (m, Nθ)
    l = torch.stack(l_vals, dim=0)  # (m,)

    GGt = G @ G.t()
    z   = torch.linalg.pinv(GGt) @ l
    u_star = G.t() @ z
    resid = G @ u_star - l

    assert torch.allclose(resid, torch.zeros_like(resid), atol=1e-10, rtol=0.0), \
        (
            "Single-output function-JVP column-space check failed.\n"
            f"  max|residual| = {float(resid.abs().max())}\n"
            f"  ||l|| = {float(l.norm())},  shape G = {tuple(G.shape)}"
        )
