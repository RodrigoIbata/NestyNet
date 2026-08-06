# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_p_model_higher_order_adjoint_audit.py
#
# Adjoint audits for higher-order JVP/VJP pairs in P_Model:
#   <V, (∂_θ grad)·v>            == <grad_VJP(V), v>
#   <W, (∂_θ Hessian)·v>         == <hess_VJP(W), v>
#   <A, (∂_θ tr Hessian)·v>      == <trhess_VJP(A), v>
#
# Canonical API shapes to avoid O==1/O>1 path differences:
#   - v_api always (O, S*Pseg) for out_dim=None (even when O==1)
#   - V (grad contractions): (B, O, Nx)
#   - W (Hessian contractions): (B, O, Nx, Nx) and symmetrized on last 2 dims
#   - A (trace contractions): (B, O)
#
import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

def _mk_model(Nx, O, S, device="cpu"):
    kw = dict(model_base_name="P_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    return net, net.base_model, torch.arange(net.base_model.num_segments)

def _build_bm_cache(bm, x, segments):
    with torch.no_grad():
        f = bm(x)
    return bm.build_cache((x, f), segments)

def _geom_from_cache(cache):
    # P_Model cache exposes: O, Nx, S, Pseg
    O, Nx, S, Pseg = cache["O"], cache["Nx"], cache["S"], cache["Pseg"]
    Ptot = O * S * Pseg
    return O, Nx, S, Pseg, Ptot

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]

def _v_api_from_flat(v_flat, O, S, Pseg):
    return v_flat.reshape(O, S * Pseg)  # canonical even when O==1

def _canon_func(Y, B, O):
    # function-level outputs (B,O) canonical
    if Y.dim() == 1: return Y.reshape(B, 1)
    return Y

def _canon_grad(T, B, O, Nx):
    # gradient-level outputs (B,O,Nx) canonical
    if T.dim() == 2: return T.reshape(B, 1, Nx)
    return T

def _canon_hess(H, B, O, Nx):
    # hessian-level outputs (B,O,Nx,Nx) canonical
    if H.dim() == 3: return H.reshape(B, 1, Nx, Nx)
    return H

# ---------------------- GRADIENT-LEVEL ADJOINT ----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])          # P_Model currently single-output
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_grad_jvp_vjp_bilinear_adjoint(Nx, O, S, B):
    torch.manual_seed(0)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    if not hasattr(bm, "grad_analytic_vjp_from_cache") or not hasattr(bm, "grad_analytic_jvp_from_cache"):
        pytest.skip("grad_analytic_* methods not available in P_Model")

    mV = min(Ptot, 8)
    mG = min(B * O * Nx, 8)

    # Orthonormal V_i in (B,O,Nx)
    QV = _orthonormal_columns(B * O * Nx, mG, x.dtype, x.device)
    V_list = [QV[:, i].clone().reshape(B, O, Nx) for i in range(mG)]

    # Orthonormal v_j in parameter space, canonical (O,S*Pseg)
    Qp = _orthonormal_columns(Ptot, mV, x.dtype, x.device)
    v_list = [_v_api_from_flat(Qp[:, j].clone(), O, S, Pseg) for j in range(mV)]

    # Precompute J v_j  -> (B,O,Nx)
    Jv_list = [_canon_grad(bm.grad_analytic_jvp_from_cache(cache, vj, out_dim=None), B, O, Nx)
               for vj in v_list]

    L = torch.zeros(mG, mV, dtype=x.dtype, device=x.device)
    R = torch.zeros_like(L)
    for i, V in enumerate(V_list):
        g = bm.grad_analytic_vjp_from_cache(cache, V, out_dim=None)  # (O,S*Pseg) or (S*Pseg)
        if g.dim() == 1: g = g.unsqueeze(0)                          # canonical (O,S*Pseg)
        for j, (vj, Jv) in enumerate(zip(v_list, Jv_list)):
            L[i, j] = (V * Jv).sum()
            R[i, j] = (g * vj).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Grad-adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------------------- HESSIAN-LEVEL ADJOINT ----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_jvp_vjp_bilinear_adjoint(Nx, O, S, B):
    torch.manual_seed(1)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    if not hasattr(bm, "grad_grad_analytic_vjp_from_cache") or not hasattr(bm, "grad_grad_analytic_jvp_from_cache"):
        pytest.skip("grad_grad_analytic_* methods not available in P_Model")

    mV = min(Ptot, 8)
    mH = min(B * O * Nx * Nx, 8)

    # Orthonormal W_i in (B,O,Nx,Nx), symmetrized
    QW = _orthonormal_columns(B * O * Nx * Nx, mH, x.dtype, x.device)
    W_list = []
    for i in range(mH):
        Wi = QW[:, i].clone().reshape(B, O, Nx, Nx)
        Wi = 0.5 * (Wi + Wi.transpose(-1, -2))
        W_list.append(Wi)

    # Orthonormal v_j in parameter space
    Qp = _orthonormal_columns(Ptot, mV, x.dtype, x.device)
    v_list = [_v_api_from_flat(Qp[:, j].clone(), O, S, Pseg) for j in range(mV)]

    # Precompute (∂_θ H)·v_j -> (B,O,Nx,Nx)
    Hv_list = [_canon_hess(bm.grad_grad_analytic_jvp_from_cache(cache, vj, out_dim=None), B, O, Nx)
               for vj in v_list]

    L = torch.zeros(mH, mV, dtype=x.dtype, device=x.device)
    R = torch.zeros_like(L)
    for i, W in enumerate(W_list):
        g = bm.grad_grad_analytic_vjp_from_cache(cache, W, out_dim=None)  # (O,S*Pseg) or (S*Pseg)
        if g.dim() == 1: g = g.unsqueeze(0)
        for j, (vj, Hv) in enumerate(zip(v_list, Hv_list)):
            L[i, j] = (W * Hv).sum()
            R[i, j] = (g * vj).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Hessian-adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# -------- Hessian-level single-output (out_dim=0) adjoint --------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_jvp_vjp_bilinear_adjoint_single_output(Nx, O, S, B):
    """
    For P_Model (O=1), this verifies that out_dim=0 produces consistent adjoint results.
    Tests: <W, (∂_θ H_o)·v> == <grad_grad_VJP(W)_o, v>
    """
    torch.manual_seed(2)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    if not hasattr(bm, "grad_grad_analytic_vjp_from_cache"):
        pytest.skip("grad_grad_analytic_vjp_from_cache not available")

    o = 0  # The first (and only) output for P_Model
    mV = min(S * Pseg, 8)
    mH = min(B * Nx * Nx, 8)

    # Orthonormal W_i in (B,Nx,Nx), symmetrized
    QW = _orthonormal_columns(B * Nx * Nx, mH, x.dtype, x.device)
    W_list = []
    for i in range(mH):
        Wi = QW[:, i].clone().reshape(B, Nx, Nx)
        Wi = 0.5 * (Wi + Wi.transpose(-1, -2))
        W_list.append(Wi)

    # Orthonormal v_j in o-th output block: (S*Pseg,)
    Qp = _orthonormal_columns(S * Pseg, mV, x.dtype, x.device)
    v_list = [Qp[:, j].clone().reshape(S * Pseg) for j in range(mV)]

    # Precompute (∂_θ H_o)·v_j -> (B,Nx,Nx)
    Hv_list = [bm.grad_grad_analytic_jvp_from_cache(cache, vj, out_dim=o) for vj in v_list]

    L = torch.zeros(mH, mV, dtype=x.dtype)
    R = torch.zeros_like(L)
    for i, W in enumerate(W_list):
        # Build full W_full with support only on output o
        W_full = torch.zeros(B, O, Nx, Nx, dtype=x.dtype)
        W_full[:, o] = W
        g_full = bm.grad_grad_analytic_vjp_from_cache(cache, W_full, out_dim=None)  # (1,S*Pseg) or (S*Pseg)
        g_o = g_full[0] if g_full.dim() == 2 else g_full  # Extract output o=0
        for j, (vj, Hv) in enumerate(zip(v_list, Hv_list)):
            L[i, j] = (W * Hv).sum()
            R[i, j] = (g_o * vj).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Hessian single-output adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------------------- HESSIAN-TRACE (Laplacian) ADJOINT ----------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_trace_jvp_vjp_bilinear_adjoint(Nx, O, S, B):
    torch.manual_seed(3)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    if not hasattr(bm, "grad_grad_trace_analytic_vjp_from_cache") or not hasattr(bm, "grad_grad_trace_analytic_jvp_from_cache"):
        pytest.skip("grad_grad_trace_analytic_* methods not available in P_Model")

    mV = min(Ptot, 8)
    mA = min(B * O, 8)

    # Orthonormal A_i in (B,O)
    QA = _orthonormal_columns(B * O, mA, x.dtype, x.device)
    A_list = [QA[:, i].clone().reshape(B, O) for i in range(mA)]

    # Orthonormal v_j in parameter space
    Qp = _orthonormal_columns(Ptot, mV, x.dtype, x.device)
    v_list = [_v_api_from_flat(Qp[:, j].clone(), O, S, Pseg) for j in range(mV)]

    # Precompute (∂_θ tr H)·v_j -> (B,O)
    tv_list = [_canon_func(bm.grad_grad_trace_analytic_jvp_from_cache(cache, vj, out_dim=None), B, O)
               for vj in v_list]

    L = torch.zeros(mA, mV, dtype=x.dtype, device=x.device)
    R = torch.zeros_like(L)
    for i, A in enumerate(A_list):
        g = bm.grad_grad_trace_analytic_vjp_from_cache(cache, A, out_dim=None)  # (O,S*Pseg) or (S*Pseg)
        if g.dim() == 1: g = g.unsqueeze(0)
        for j, (vj, tv) in enumerate(zip(v_list, tv_list)):
            L[i, j] = (A * tv).sum()
            R[i, j] = (g * vj).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Trace-adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# -------- Hessian-trace single-output (out_dim=0) adjoint --------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
@pytest.mark.parametrize("B", [1, 3])
def test_hessian_trace_jvp_vjp_bilinear_adjoint_single_output(Nx, O, S, B):
    """
    For P_Model (O=1), this verifies that out_dim=0 produces consistent adjoint results.
    Tests: <A, (∂_θ tr H_o)·v> == <grad_grad_trace_VJP(A)_o, v>
    """
    torch.manual_seed(4)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) == (1, Nx, S)

    if not hasattr(bm, "grad_grad_trace_analytic_vjp_from_cache"):
        pytest.skip("grad_grad_trace_analytic_vjp_from_cache not available")

    o = 0  # The first (and only) output for P_Model
    mV = min(S * Pseg, 8)
    mA = min(B, 8)

    # Orthonormal A_i in (B,) for output o
    QA = _orthonormal_columns(B, mA, x.dtype, x.device)
    A_list = [QA[:, i].clone().reshape(B) for i in range(mA)]

    # Orthonormal v_j in (S*Pseg,)
    Qp = _orthonormal_columns(S * Pseg, mV, x.dtype, x.device)
    v_list = [Qp[:, j].clone().reshape(S * Pseg) for j in range(mV)]

    # Precompute (∂_θ trH_o)·v_j -> (B,)
    tv_list = [bm.grad_grad_trace_analytic_jvp_from_cache(cache, vj, out_dim=o).reshape(B)
               for vj in v_list]

    L = torch.zeros(mA, mV, dtype=x.dtype)
    R = torch.zeros_like(L)
    for i, A in enumerate(A_list):
        A_full = torch.zeros(B, O, dtype=x.dtype)
        A_full[:, o] = A
        g_full = bm.grad_grad_trace_analytic_vjp_from_cache(cache, A_full, out_dim=None)  # (1,S*Pseg) or (S*Pseg)
        g_o = g_full[0] if g_full.dim() == 2 else g_full  # Extract output o=0
        for j, (vj, tv) in enumerate(zip(v_list, tv_list)):
            L[i, j] = (A * tv).sum()
            R[i, j] = (g_o * vj).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Trace single-output adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"
