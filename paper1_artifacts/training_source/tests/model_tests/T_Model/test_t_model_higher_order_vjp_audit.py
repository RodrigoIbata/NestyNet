# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_t_model_higher_order_vjp_audit.py
#
# Column-space and adjointness audits for higher-order VJPs in T_Model:
#   - grad_analytic_vjp_from_cache           : J_{∇f}ᵀ · U        (U ∈ R^{B×Nx})
#   - grad_grad_analytic_vjp_from_cache      : J_{H}ᵀ · W         (W ∈ R^{B×Nx×Nx}, sym)
#   - grad_grad_trace_analytic_vjp_from_cache: J_{tr H}ᵀ · a      (a ∈ R^{B×1})
#
# "Matches autograd": compare to ∂ s / ∂θ for the appropriate contraction.
# "Adjointness": inner-product consistency with the corresponding JVPs.

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

# ----------------------- helpers -----------------------

def _mk_model(Nx, O, S, device="cpu"):
    # T_Model is single-output in current implementation; we parametrize O=[1] below.
    kw = dict(model_base_name="T_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    return net, net.base_model, torch.arange(net.base_model.num_segments)

def _build_bm_cache(bm, x, segments):
    with torch.no_grad():
        f = bm(x)
    return bm.build_cache((x, f), segments)

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    # T_Model cache directly provides Pseg and O=1
    O = cache["O"]
    Nx = cache["Nx"]
    S = cache["S"]
    Pseg = cache["Pseg"]  # = 1 + Nx + Lt + 1 for T_Model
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

def _autograd_grad_map(bm, x):
    # ∇_x f(x): (B,1,Nx)
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)                          # (B,1)
    g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    Jx = g.unsqueeze(1)                    # (B,1,Nx)
    return x_req, f, Jx

def _autograd_hessian_columns(bm, x):
    # Return columns of H for the single output: hv_cols[j] has shape (B,Nx)
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)                          # (B,1)
    g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
    Nx = x.shape[1]
    hv_cols = [torch.autograd.grad(g[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
               for j in range(Nx)]         # list[(B,Nx)]
    return x_req, f, g, hv_cols            # g is (B,Nx)

def _require(bm, name):
    if not hasattr(bm, name):
        pytest.skip(f"{name} not implemented on T_Model")

# ----------------------- tests: grad VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])         # T_Model is single-output
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(100)
    _, bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_analytic_vjp_from_cache")
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP for ∇f
    U = torch.randn(B, Nx, dtype=x.dtype)        # (B,Nx)
    JTv = bm.grad_analytic_vjp_from_cache(cache, U)  # expect (1, S*Pseg) or (S*Pseg,)

    # Autograd reference: s = <U, ∇_x f>, grad_θ s
    x_req, f, Jx = _autograd_grad_map(bm, x)     # Jx: (B,1,Nx)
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
    torch.manual_seed(101)
    _, bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_analytic_vjp_from_cache")
    _require(bm, "grad_analytic_jvp_from_cache")
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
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
    torch.manual_seed(102)
    _, bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_analytic_vjp_from_cache")
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP on H
    W = torch.randn(B, Nx, Nx, dtype=x.dtype)
    W = 0.5 * (W + W.transpose(-1, -2))
    JTv = bm.grad_grad_analytic_vjp_from_cache(cache, W)   # (1, S*Pseg) or (S*Pseg,)

    # Autograd reference: s = <W, H>
    x_req, f, g, hv_cols = _autograd_hessian_columns(bm, x)  # hv_cols[j]: (B,Nx)
    ps = list(bm.parameters())
    s = sum((W[:, :, j] * hv_cols[j]).sum() for j in range(Nx))
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    # Scatter into flat params (O=1)
    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=2e-10, rtol=0.0), f"Hessian-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(103)
    _, bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_analytic_vjp_from_cache")
    _require(bm, "grad_grad_analytic_jvp_from_cache")
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    W = torch.randn(B, Nx, Nx, dtype=x.dtype)
    W = 0.5 * (W + W.transpose(-1, -2))
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)

    lhs = (bm.grad_grad_analytic_vjp_from_cache(cache, W).reshape(-1) * v_api).sum()
    Hv = bm.grad_grad_analytic_jvp_from_cache(cache, v_api)  # (B,Nx,Nx) or (B,1,Nx,Nx)
    if Hv.dim() == 3:
        rhs = (W * Hv).sum()
    else:
        rhs = (W.unsqueeze(1) * Hv).sum()
    assert torch.allclose(lhs, rhs, atol=2e-10, rtol=0.0), f"Hessian VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"

# ----------------------- tests: trace(H) VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(104)
    _, bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_trace_analytic_vjp_from_cache")
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP for tr(H); pass (B,1) to match (B,O)
    a = torch.randn(B, 1, dtype=x.dtype)
    JTv = bm.grad_grad_trace_analytic_vjp_from_cache(cache, a)  # (1, S*Pseg) or (S*Pseg,)

    # Autograd reference: s = <a, tr(H)>
    x_req, f, g, hv_cols = _autograd_hessian_columns(bm, x)
    ps = list(bm.parameters())
    trH = sum(hv_cols[i][:, i] for i in range(Nx)).unsqueeze(1)  # (B,1)
    s = (a * trH).sum()

    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=2e-10, rtol=0.0), f"trace(H)-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(105)
    _, bm, seg = _mk_model(Nx, O, S)
    _require(bm, "grad_grad_trace_analytic_vjp_from_cache")
    _require(bm, "grad_grad_trace_analytic_jvp_from_cache")
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    a = torch.randn(B, 1, dtype=x.dtype)    # (B,1)
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg)

    lhs = (bm.grad_grad_trace_analytic_vjp_from_cache(cache, a).reshape(-1) * v_api).sum()
    tv = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_api)  # (B,1) or (B,)
    tv2d = tv if tv.dim() == 2 else tv.unsqueeze(-1)               # ensure (B,1)
    rhs = (a * tv2d).sum()
    assert torch.allclose(lhs, rhs, atol=2e-10, rtol=0.0), f"trace(H) VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"
