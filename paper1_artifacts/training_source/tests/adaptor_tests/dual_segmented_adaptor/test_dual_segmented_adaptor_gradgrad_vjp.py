# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_dual_segmented_adaptor_gradgrad_vjp.py
import pytest
import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp
from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

torch.set_default_dtype(torch.float64)

def _flat_grads_tsop(params, grads):
    zs = [(g if g is not None else torch.zeros_like(p)) for p, g in zip(params, grads)]
    return torch.cat([z.reshape(-1) for z in zs])  # (P,)

def _row_ostp_from_tsop_grads(params, grads, base_model):
    return tsop_to_ostp(_flat_grads_tsop(params, grads), base_model).unsqueeze(0)

def _mk_models(Nx, O0, num_segments):
    kw = dict(model_base_name='G_Model', model_scale=1.0, dtype=torch.float64, device='cpu', num_segments=num_segments)
    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=1,  Nx_size=O0, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(m1.base_model.num_segments))
    dual = DualSegmentedAdaptor(s0, s1)
    return s0, s1, dual

# ---------------------------------------------------------------------
# (H) leg only: ∂/∂θ0 ⟨g1 ⊗ W, H0⟩  (g1 held constant)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("num_segments", [1,2])
def test_stage0_H_leg_only(num_segments):
    torch.manual_seed(0)
    Nx, O0, B = 2, 2, 1
    s0, s1, dual = _mk_models(Nx, O0, num_segments)

    x0 = torch.randn(Nx); x = x0.unsqueeze(0)
    with torch.no_grad():
        y = dual(x)
    cache = dual.build_cache((x, y))

    # Weight on x-Hessian: (B,Nx,Nx)
    Wb = torch.randn(B, Nx, Nx)

    # ---- analytic H-leg via adaptor code path ----
    # W0 = g1 ⊗ W, fed to *base_model* grad_grad_analytic_vjp_from_cache (stage-0 only)
    g1_adapt = s1.grad(cache['stage1']).squeeze(1)          # (B,O0) (already numeric)
    W4_0 = g1_adapt.unsqueeze(-1).unsqueeze(-1) * Wb.unsqueeze(1)   # (B,O0,Nx,Nx)
    g0_H_an = s0.base_model.grad_grad_analytic_vjp_from_cache(cache['stage0'], W4_0, out_dim=None)  # (O0, S0*Pseg0)
    g0_H_an = g0_H_an.reshape(1, -1).contiguous()            # (1, P0)

    # ---- autograd reference for H-leg (g1 detached/constant) ----
    # s_H0(θ0) = Σ_k g1_k * <W, H0_k(x; θ0)>, with g1 detached to isolate the H0 leg.
    g1_det = g1_adapt.detach()                               # (B,O0)
    x0_req = x0.clone().requires_grad_(True)

    def H0_k_of_x(k, xv):
        # scalar h_k(x): take Hessian wrt x; create_graph=True to allow d/dθ0 later
        def h_scalar(z):
            return s0(z.unsqueeze(0))[0, k]
        return torch.autograd.functional.hessian(h_scalar, xv, create_graph=True)

    s_H = 0.0
    for k in range(O0):
        Hk = H0_k_of_x(k, x0_req)                            # (Nx,Nx), graph carries θ0-dependence
        s_H = s_H + g1_det[0, k] * (Hk * Wb[0]).sum()

    ps0 = list(s0.base_model.parameters())
    g0_H_ref_tsop = torch.autograd.grad(s_H, ps0, allow_unused=True)
    g0_H_ref = _row_ostp_from_tsop_grads(ps0, g0_H_ref_tsop, s0.base_model)  # (1,P0)

    assert torch.allclose(g0_H_an, g0_H_ref, atol=1e-8, rtol=1e-8), \
        f"H-leg mismatch: max|Δ|={float((g0_H_an-g0_H_ref).abs().max())}"

# ---------------------------------------------------------------------
# Full gradient of ⟨W, H_f(x)⟩ w.r.t. stage-major OSTP matches analytic
# ---------------------------------------------------------------------
@pytest.mark.parametrize("num_segments", [1,2])
def test_full_gradgrad_vjp_matches_autograd(num_segments):
    torch.manual_seed(1)
    Nx, O0, B = 2, 2, 1
    s0, s1, dual = _mk_models(Nx, O0, num_segments)

    x0 = torch.randn(Nx); x = x0.unsqueeze(0)
    with torch.no_grad():
        y = dual(x)
    cache = dual.build_cache((x, y))

    Wb = torch.randn(B, Nx, Nx)                 # (B,Nx,Nx)

    # ---- analytic: single call returns stage-major OSTP row [g0 | g1] ----
    g_an = dual.grad_grad_analytic_vjp_from_cache(cache, Wb, out_dim=None)  # (1, P0+P1)

    # ---- autograd ground truth: s(θ) = <W, H_f(x;θ)>; then ∂s/∂θ ----
    def f_scalar(z):
        return dual(z.unsqueeze(0)).sum()

    # Hessian wrt x with create_graph to allow d/dθ of H
    Hf = torch.autograd.functional.hessian(f_scalar, x0, create_graph=True)  # (Nx,Nx)
    s  = (Hf * Wb[0]).sum()

    ps0 = list(s0.base_model.parameters())
    ps1 = list(s1.base_model.parameters())
    grads = torch.autograd.grad(s, ps0 + ps1, allow_unused=True)

    g0_ref = _row_ostp_from_tsop_grads(ps0, grads[:len(ps0)], s0.base_model)
    g1_ref = _row_ostp_from_tsop_grads(ps1, grads[len(ps0):], s1.base_model)
    g_ref  = torch.cat([g0_ref, g1_ref], dim=-1)            # (1, P0+P1)

    assert torch.allclose(g_an, g_ref, atol=1e-8, rtol=1e-8), \
        f"Full gradgrad VJP mismatch: max|Δ|={float((g_an-g_ref).abs().max())}"
