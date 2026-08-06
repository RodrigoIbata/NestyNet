# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# VJP audits for the *time-derivative* operator of P_Time_Model:
#  1) Jᵀ·v matches autograd ∂/∂θ <v, ∂f/∂t>
#  2) Adjointness: ⟨Jᵀ v, w⟩ = ⟨v, J w⟩

import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED       = 31337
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

def _ostp_indices_into_param_flat(bm, segments):
    # Map local (OSTP, segment-by-segment) block to the global flat parameter vector p
    a_idx, b_idx, c_idx, K_idx, global_map, _ = bm.block_indices_for_segments(
        0, 0, segments.to(bm.device))
    return global_map  # indices into concat([a_fit, b_fit, c_fit, K_fit])

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[1,3])
def test_tgrad_vjp_matches_autograd_param_grads(Nx, S, B):
    torch.manual_seed(SEED)
    bm, seg = _mk_model(Nx=Nx, O=1, S=S)
    x = torch.randn(B, Nx)
    t = torch.randn(B, requires_grad=True)

    cache = _build_cache(bm, x, t.detach(), seg)

    # 1) Analytic VJP in public shape (1, S*Pseg)
    v = torch.randn(B)                                # weights in output space
    JTv = bm.tgrad_analytic_vjp_from_cache(cache, v).view(-1)  # (S*Pseg,)

    # 2) Autograd gradient of s = <v, ∂f/∂t> w.r.t. true Parameters
    f = bm(x, t)
    dfdt, = torch.autograd.grad(f.sum(), t, create_graph=True, retain_graph=True)
    s = (v * dfdt).sum()
    ps = list(bm.parameters())
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_param = _flatten_params(ps, grads)

    # 3) Scatter analytic VJP (OSTP per segment) into the flat parameter order
    idx = _ostp_indices_into_param_flat(bm, seg)
    g_an = torch.zeros_like(g_param)
    g_an[idx] = JTv

    # 4) Compare
    diff = (g_an - g_param).abs().max()
    assert torch.allclose(g_an, g_param, atol=1e-10, rtol=0.0), \
        f"Time-VJP vs autograd mismatch: max|Δ|={float(diff)} (shape={tuple(g_an.shape)})"

@pytest.mark.parametrize("S",[2])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[3])
def test_tgrad_vjp_is_adjoint_of_jvp(Nx, S, B):
    torch.manual_seed(SEED + 1)
    bm, seg = _mk_model(Nx=Nx, O=1, S=S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)

    cache = _build_cache(bm, x, t, seg)
    S_c, Pseg = cache["S"], cache["Pseg"]

    v = torch.randn(B)                    # lives in output space (B,)
    w = torch.randn(S_c * Pseg)           # lives in parameter-block space

    # ⟨Jᵀ v , w⟩
    JTv = bm.tgrad_analytic_vjp_from_cache(cache, v).view(-1)  # (S*Pseg,)
    lhs = (JTv * w).sum()

    # ⟨v , J w⟩
    Jw = bm.tgrad_analytic_jvp_from_cache(cache, w).view(B)    # (B,)
    rhs = (v * Jw).sum()

    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), \
        f"Adjointness (time) failed: |⟨Jᵀv,w⟩-⟨v,Jw⟩|={float((lhs-rhs).abs())}"
