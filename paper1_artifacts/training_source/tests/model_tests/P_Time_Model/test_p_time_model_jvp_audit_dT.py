# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# Column-space audit for the *time-derivative* JVP of P_Time_Model.
# We verify existence of u s.t. G u = l, where rows of G are
#   r_i^T = ∂(A_i · ∂f/∂t)/∂θ   (autograd, flattened)
# and l_i = <A_i , J v> with J = J_{∂f/∂t,θ} (analytic JVP).

import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED       = 2025
TIME_BASIS = 2

def _mk_model(Nx=2, O=1, S=2, device="cpu"):
    bm = P_Time_Model(
        Nout_size=O,
        Nx_size=Nx,
        num_segments=S,
        model_scale=0.7,
        dtype=torch.float64,
        device=device,
        seg_width=Nx,
        time_basis_dim=TIME_BASIS,
        t_center=0.0,
        t_scale=1.0,
    )
    seg = torch.arange(bm.num_segments)
    return bm, seg

def _build_cache(bm, x, t, seg):
    with torch.no_grad():
        f = bm(x, t)
    return bm.build_cache((x, t, f), seg)

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[1,3])
def test_tgrad_jvp_columnspace_membership(Nx, S, B):
    torch.manual_seed(SEED)
    bm, seg = _mk_model(Nx=Nx, O=1, S=S)
    x = torch.randn(B, Nx)
    t = torch.randn(B, requires_grad=True)
    cache = _build_cache(bm, x, t.detach(), seg)   # cache uses values only

    S_c, Pseg = cache["S"], cache["Pseg"]
    v = torch.randn(S_c * Pseg)                    # OSTP-packed direction
    Y_an = bm.tgrad_analytic_jvp_from_cache(cache, v)   # (B,1)
    Y_an = Y_an.view(B)                             # unify to (B,)

    ps = list(bm.parameters())
    m = max(2 * B, B + 1)                           # overdetermined system
    G_rows, l_vals = [], []

    for _ in range(m):
        A = torch.randn(B)                          # contract in output space

        # Left-hand side scalar via analytic JVP: l = <A, J v>
        l_vals.append((A * Y_an).sum().detach())

        # Autograd row: r = ∂(A·∂f/∂t)/∂θ
        f = bm(x, t)
        dfdt, = torch.autograd.grad(f.sum(), t, create_graph=True, retain_graph=True)
        s = (A * dfdt).sum()
        grads = torch.autograd.grad(s, ps, allow_unused=True)
        r = _flatten_params(ps, grads)
        G_rows.append(r.unsqueeze(0))

    G = torch.cat(G_rows, dim=0)     # (m, Nθ)
    l = torch.stack(l_vals, dim=0)   # (m,)

    # Least-norm solution u* via pseudo-inverse; check residual
    GGt = G @ G.t()
    z   = torch.linalg.pinv(GGt) @ l
    u_star = G.t() @ z
    resid = G @ u_star - l

    assert torch.allclose(resid, torch.zeros_like(resid), atol=1e-10, rtol=0.0), \
        (
            "Time-JVP column-space check failed.\n"
            f"  max|residual| = {float(resid.abs().max())}\n"
            f"  ||l|| = {float(l.norm())},  shape G = {tuple(G.shape)}"
        )
