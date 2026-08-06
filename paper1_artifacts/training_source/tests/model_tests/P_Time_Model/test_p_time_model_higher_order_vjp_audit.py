# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_p_time_model_higher_order_vjp_audit.py
#
# Column-space and adjointness audits for higher-order VJPs in P_Time_Model:
#   - grad_analytic_vjp_from_cache           : J_{∇f}ᵀ · U        (U ∈ R^{B×Nx})
#   - grad_grad_analytic_vjp_from_cache      : J_{H}ᵀ · W         (W ∈ R^{B×Nx×Nx}, sym)
#   - grad_grad_trace_analytic_vjp_from_cache: J_{tr H}ᵀ · a      (a ∈ R^{B×1})
#
# "Matches autograd": compare to ∂ s / ∂θ for the appropriate contraction.
# "Adjointness": inner-product consistency with the corresponding JVPs.

import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED = 42
TIME_BASIS = 2

# ----------------------- helpers -----------------------

def _mk_model(Nx, O, S, device="cpu"):
    # P_Time_Model is single-output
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
    return bm, seg

def _build_bm_cache(bm, x, t, segments):
    with torch.no_grad():
        f = bm(x, t)
    return bm.build_cache((x, t, f), segments)

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    # P_Time_Model cache directly provides Pseg and O=1
    O = cache["O"]
    Nx = cache["Nx"]
    S = cache["S"]
    Pseg = cache["Pseg"]
    Ptot = O * S * Pseg
    return O, Nx, S, Pseg, Ptot

def _ostp_maps(bm, segments):
    # Map from local OSTP buffer (all outputs, segments) into global flat params
    a_i, b_i, c_i, K_i, analytic_to_global_map, dimension_map = \
        bm.block_indices_for_segments(0, 0, segments.to(bm.device))
    return analytic_to_global_map, dimension_map

def _scatter_os_vjp_to_param_flat(bm, segments, JTv_os, ps, dtype):
    # JTv_os: (O, S*Pseg) or (S*Pseg,) -> flatten into true parameter vector
    idx_map, dim_map = _ostp_maps(bm, segments)
    if JTv_os.dim() == 1: JTv_os = JTv_os.unsqueeze(0)  # (1, SPseg)
    O = JTv_os.shape[0]
    local = torch.zeros(idx_map.numel(), dtype=dtype, device=idx_map.device)
    for o in range(O):
        mask = (dim_map == o)
        assert int(mask.sum().item()) == JTv_os.shape[1], "shape mismatch in OSTP scatter"
        local[mask] = JTv_os[o]
    g_param = torch.zeros(sum(p.numel() for p in ps), dtype=dtype, device=idx_map.device)
    g_param[idx_map] = local
    return g_param

def _autograd_grad_map(bm, x, t):
    # ∇_x f(x,t): (B,1,Nx)
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)                   # (B,1)
    g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    Jx = g.unsqueeze(1)                    # (B,1,Nx)
    return x_req, t_req, f, Jx

def _autograd_hessian_columns(bm, x, t):
    # Return columns of H for the single output: hv_cols[j] has shape (B,Nx)
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)                   # (B,1)
    g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    Nx = x.shape[1]
    hv_cols = [torch.autograd.grad(g[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
               for j in range(Nx)]         # list[(B,Nx)]
    return x_req, t_req, f, g, hv_cols     # g is (B,Nx)

def _require(bm, name):
    if not hasattr(bm, name):
        pytest.skip(f"{name} not implemented on P_Time_Model")

# ----------------------- tests: grad VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])         # P_Time_Model is single-output
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(SEED + 100)
    bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_analytic_vjp_from_cache")
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP for ∇f
    U = torch.randn(B, Nx, dtype=x.dtype)        # (B,Nx)
    JTv = bm.grad_analytic_vjp_from_cache(cache, U)  # expect (1, S*Pseg) or (S*Pseg,)

    # Autograd reference: s = <U, ∇_x f>, grad_θ s
    x_req, t_req, f, Jx = _autograd_grad_map(bm, x, t)  # Jx: (B,1,Nx)
    ps = list(bm.parameters())
    s = (U.unsqueeze(1) * Jx).sum()
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    # Scatter per-output OSTP into flat params (O=1)
    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=1e-10, rtol=0.0), f"grad-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(SEED + 101)
    bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_analytic_vjp_from_cache")
    _require(bm, "grad_analytic_jvp_from_cache")
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    U = torch.randn(B, Nx, dtype=x.dtype)        # (B,Nx)
    v = torch.randn(Ptot, dtype=x.dtype)         # (S*Pseg,)
    v_api = v.view(S * Pseg)

    lhs = (bm.grad_analytic_vjp_from_cache(cache, U).reshape(-1) * v_api).sum()
    Jv = bm.grad_analytic_jvp_from_cache(cache, v_api)   # expect (B,Nx) or (B,1,Nx)
    if Jv.dim() == 2:  # (B,Nx)
        rhs = (U * Jv).sum()
    else:              # (B,1,Nx)
        rhs = (U.unsqueeze(1) * Jv).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), f"grad VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"

# ----------------------- tests: Hessian VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(SEED + 102)
    bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_analytic_vjp_from_cache")
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP for Hessian H
    W = torch.randn(B, Nx, Nx, dtype=x.dtype)
    W = 0.5 * (W + W.transpose(-1, -2))              # symmetrize
    JTv = bm.grad_grad_analytic_vjp_from_cache(cache, W)  # (1, S*Pseg) or (S*Pseg,)

    # Autograd reference: s = Σ_j <W[:,j], H[:,j]>, grad_θ s
    x_req, t_req, f, g, hv_cols = _autograd_hessian_columns(bm, x, t)
    ps = list(bm.parameters())
    s = sum((W[:, :, j] * hv_cols[j]).sum() for j in range(Nx))
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=1e-10, rtol=0.0), f"Hessian-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(SEED + 103)
    bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_analytic_vjp_from_cache")
    _require(bm, "grad_grad_analytic_jvp_from_cache")
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    W = torch.randn(B, Nx, Nx, dtype=x.dtype)
    W = 0.5 * (W + W.transpose(-1, -2))
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)

    lhs = (bm.grad_grad_analytic_vjp_from_cache(cache, W).reshape(-1) * v_api).sum()
    Hv = bm.grad_grad_analytic_jvp_from_cache(cache, v_api)   # (B,Nx,Nx) or (B,1,Nx,Nx)
    if Hv.dim() == 3:  # (B,Nx,Nx)
        rhs = (W * Hv).sum()
    else:              # (B,1,Nx,Nx)
        rhs = (W.unsqueeze(1) * Hv).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), f"Hessian VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"

# ----------------------- tests: Trace-Hessian VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(SEED + 104)
    bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_trace_analytic_vjp_from_cache")
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP for tr(H)
    a = torch.randn(B, dtype=x.dtype)                    # (B,)
    JTv = bm.grad_grad_trace_analytic_vjp_from_cache(cache, a)  # (1, S*Pseg) or (S*Pseg,)

    # Autograd reference: s = <a, tr(H)>, grad_θ s
    x_req, t_req, f, g, hv_cols = _autograd_hessian_columns(bm, x, t)
    tr_H = torch.stack([hv_cols[j][:, j] for j in range(Nx)], dim=1).sum(dim=1)  # (B,)
    ps = list(bm.parameters())
    s = (a * tr_H).sum()
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=1e-10, rtol=0.0), f"Trace-Hessian-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(SEED + 105)
    bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_trace_analytic_vjp_from_cache")
    _require(bm, "grad_grad_trace_analytic_jvp_from_cache")
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    a = torch.randn(B, dtype=x.dtype)
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)

    lhs = (bm.grad_grad_trace_analytic_vjp_from_cache(cache, a).reshape(-1) * v_api).sum()
    tr_Jv = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_api)  # (B,) or (B,1)
    if tr_Jv.dim() == 1:  # (B,)
        rhs = (a * tr_Jv).sum()
    else:                 # (B,1)
        rhs = (a.unsqueeze(1) * tr_Jv).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), f"Trace-Hessian VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"
