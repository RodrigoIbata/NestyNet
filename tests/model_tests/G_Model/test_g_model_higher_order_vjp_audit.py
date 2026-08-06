# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_g_model_higher_order_vjp_audit.py
#
# Column-space and adjointness audits for higher-order VJPs in G_Model:
#   - grad_analytic_vjp_from_cache           : J_{∇f}ᵀ · U        (U ∈ R^{B×O×Nx})
#   - grad_grad_analytic_vjp_from_cache      : J_{H}ᵀ · W         (W ∈ R^{B×O×Nx×Nx}, sym over last 2 dims)
#   - grad_grad_trace_analytic_vjp_from_cache: J_{tr H}ᵀ · a      (a ∈ R^{B×O})
#
# For “matches autograd” we compare directly to ∂ s / ∂θ where s is the
# appropriate scalar contraction. For adjointness we compare inner products
# against the already-audited JVPs.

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

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    # Mirror your JVP audit geometry
    K = cache["K"]                               # (O,Nx,W) or (O,Nx,W,S)
    O, Nx, W = K.shape[0], K.shape[1], K.shape[2]
    S = K.shape[3] if K.dim() == 4 else 1
    Pseg = W + W + W * Nx
    Ptot = O * (S * Pseg)
    return O, Nx, S, Pseg, Ptot

def _ostp_maps(bm, segments):
    # Map from local OSTP buffer (all outputs, segments) into global flat params
    a_i, b_i, c_i, K_i, analytic_to_global_map, dimension_map = \
        bm.block_indices_for_segments(0, 0, segments.to(bm.device))
    return analytic_to_global_map, dimension_map

def _scatter_os_vjp_to_param_flat(bm, segments, JTv_os, ps, dtype):
    # JTv_os: (O, S*Pseg) or (S*Pseg,) -> flatten into true parameter vector
    idx_map, dim_map = _ostp_maps(bm, segments)
    if JTv_os.dim() == 1: JTv_os = JTv_os.unsqueeze(0)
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
    # ∇_x f(x): (B,O,Nx)
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    O = f.shape[1]
    rows = [torch.autograd.grad(f[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            for i in range(O)]
    Jx = torch.stack(rows, dim=1)  # (B,O,Nx)
    return x_req, f, Jx

def _autograd_hessian_columns(bm, x):
    # Return columns of H per output: hv_cols[o][j] has shape (B,Nx)
    x_req = x.clone().requires_grad_(True)
    f = bm(x_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    O, Nx = f.shape[1], x.shape[1]
    g_rows = [torch.autograd.grad(f[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
              for i in range(O)]
    hv_cols = [[None for _ in range(Nx)] for _ in range(O)]
    for o in range(O):
        for j in range(Nx):
            hv_cols[o][j] = torch.autograd.grad(g_rows[o][:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
    return x_req, f, g_rows, hv_cols

# ----------------------- tests: grad VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(10)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP
    U = torch.randn(B, O, Nx, dtype=x.dtype) if O > 1 else torch.randn(B, Nx, dtype=x.dtype)
    JTv = bm.grad_analytic_vjp_from_cache(cache, U)

    # Autograd reference: s = <U, ∇_x f>, grad_θ s
    x_req, f, Jx = _autograd_grad_map(bm, x)
    ps = list(bm.parameters())
    s = (U.unsqueeze(1) * Jx if O == 1 else U * Jx).sum()
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    # Scatter OSTP (per-output) into flat parameter vector
    JTv_os = JTv if O > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=1e-10, rtol=0.0), f"grad-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(11)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    U = torch.randn(B, O, Nx, dtype=x.dtype) if O > 1 else torch.randn(B, Nx, dtype=x.dtype)
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg) if O == 1 else v.view(O, S * Pseg)

    lhs = (bm.grad_analytic_vjp_from_cache(cache, U).reshape(-1) * v_api.reshape(-1)).sum()
    Jv = bm.grad_analytic_jvp_from_cache(cache, v_api)
    if Jv.dim() == 2: Jv = Jv.unsqueeze(1)  # (B,1,Nx) when O==1
    rhs = ( (U.unsqueeze(1) * Jv).sum() if O == 1 else (U * Jv).sum() )
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), f"grad VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"

# ----------------------- tests: Hessian VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(12)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP on H
    W = torch.randn(B, O, Nx, Nx, dtype=x.dtype) if O > 1 else torch.randn(B, Nx, Nx, dtype=x.dtype)
    W = 0.5 * (W + W.transpose(-1, -2))
    JTv = bm.grad_grad_analytic_vjp_from_cache(cache, W)

    # Autograd reference: s = <W, H>
    x_req, f, g_rows, hv_cols = _autograd_hessian_columns(bm, x)
    ps = list(bm.parameters())
    if O == 1:
        s = sum((W[:, :, j] * hv_cols[0][j]).sum() for j in range(Nx))
    else:
        s = sum((W[:, o, :, j] * hv_cols[o][j]).sum()
                for o in range(O) for j in range(Nx))
    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    # Scatter per-output OSTP into flat params
    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=2e-10, rtol=0.0), f"Hessian-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(13)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    W = torch.randn(B, O, Nx, Nx, dtype=x.dtype) if O > 1 else torch.randn(B, Nx, Nx, dtype=x.dtype)
    W = 0.5 * (W + W.transpose(-1, -2))
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg) if O == 1 else v.view(O, S * Pseg)

    lhs = (bm.grad_grad_analytic_vjp_from_cache(cache, W).reshape(-1) * v_api.reshape(-1)).sum()
    Hv = bm.grad_grad_analytic_jvp_from_cache(cache, v_api)
    if Hv.dim() == 3: Hv = Hv.unsqueeze(1)  # (B,1,Nx,Nx) when O==1
    rhs = ( (W.unsqueeze(1) * Hv).sum() if O == 1 else (W * Hv).sum() )
    assert torch.allclose(lhs, rhs, atol=2e-10, rtol=0.0), f"Hessian VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"

# ----------------------- tests: trace(H) VJP -----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_vjp_matches_autograd(Nx, O, S, B):
    torch.manual_seed(14)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Analytic VJP for tr(H)
    # Always pass (B,O) to the VJP, even when O==1
    a = torch.randn(B, O, dtype=x.dtype)
    JTv = bm.grad_grad_trace_analytic_vjp_from_cache(cache, a)

    # Autograd reference: s = <a, tr(H)>
    x_req, f, g_rows, hv_cols = _autograd_hessian_columns(bm, x)
    ps = list(bm.parameters())

    if O == 1:
        # Build (B,1) trace to match a.shape
        trH = sum(hv_cols[0][i][:, i] for i in range(Nx)).unsqueeze(1)  # (B,1)
    else:
        trH = torch.stack([sum(hv_cols[o][i][:, i] for i in range(Nx))  # (B,)
                           for o in range(O)], dim=1)                   # (B,O)
    s = (a * trH).sum()

    grads = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref = _flatten_params(ps, grads)

    JTv_os = JTv if JTv.dim() > 1 else JTv.view(-1)
    g_an = _scatter_os_vjp_to_param_flat(bm, seg, JTv_os, ps, dtype=x.dtype)

    assert g_an.shape == g_ref.shape
    diff = (g_an - g_ref).abs().max()
    assert torch.allclose(g_an, g_ref, atol=2e-10, rtol=0.0), f"trace(H)-VJP mismatch: max|Δ|={float(diff)}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1, 2])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_trace_hessian_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(15)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache); assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Always pass (B,O) to the VJP, even when O==1
    a = torch.randn(B, O, dtype=x.dtype)
    v = torch.randn(Ptot, dtype=x.dtype)
    v_api = v.view(S * Pseg) if O == 1 else v.view(O, S * Pseg)

    lhs = (bm.grad_grad_trace_analytic_vjp_from_cache(cache, a).reshape(-1) * v_api.reshape(-1)).sum()
    tv = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v_api)
    tv2d = tv if tv.dim() == 2 else tv.unsqueeze(-1)  # ensure (B,O)
    rhs = (a * tv2d).sum()
    assert torch.allclose(lhs, rhs, atol=2e-10, rtol=0.0), f"trace(H) VJP/JVP adjointness failed: |Δ|={float((lhs-rhs).abs())}"
