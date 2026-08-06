# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_g_model_jvp_vjp_adjoint_audit.py
#
# Adjoint audit for function-level JVP/VJP of G_Model:
#   <A, J v>  ==  <J^T A, v>
# using only the analytic primitives:
#   - analytic_jvp_from_cache
#   - analytic_vjp_from_cache
#
# Notes:
#   * Handles O=1 carefully: JVP returns (B,1); we contract against (B,) after reshape.
#   * Avoids non-contiguous .view on QR columns; use .reshape(...) on a cloned vector.
#
import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

# ---------- helpers ----------

def _mk_model(Nx,O,S,device="cpu"):
    kw = dict(model_base_name="G_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    bm  = net.base_model
    seg = torch.arange(bm.num_segments)
    return net, bm, seg

def _build_bm_cache(bm, x, segments):
    with torch.no_grad():
        f = bm(x)
    return bm.build_cache((x, f), segments)

def _geom_from_cache(cache):
    K = cache["K"]                         # (O,Nx,W) or (O,Nx,W,S)
    O, Nx, W = K.shape[0], K.shape[1], K.shape[2]
    S = K.shape[3] if K.dim()==4 else 1
    Pseg = W + W + W*Nx
    Ptot = O * S * Pseg
    return O, Nx, S, Pseg, Ptot

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]

def _pack_v_api_from_flat(v_flat, O, S, Pseg):
    return v_flat.view(S*Pseg) if O==1 else v_flat.view(O, S*Pseg)

# ---------- adjoint audit over all outputs ----------

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1,2])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_jvp_vjp_bilinear_adjoint(Nx, O, S, B):
    torch.manual_seed(0)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Sizes of test sets (small but well-conditioned)
    mA = min(B*O, 6)
    mV = min(Ptot, 8)

    # Orthonormal A_i in output space (flattened then reshaped safely)
    QA = _orthonormal_columns(B*O, mA, x.dtype, x.device)  # (B*O, mA)
    A_list = []
    for i in range(mA):
        vec = QA[:, i].clone()          # contiguous 1D
        A_i = vec.reshape(B, O)         # safe reshape (copy if needed)
        if O == 1: A_i = A_i.reshape(B)
        A_list.append(A_i)

    # Orthonormal v_j in parameter space, packed to API shape
    QV = _orthonormal_columns(Ptot, mV, x.dtype, x.device)  # (Ptot, mV)
    V_list = [ _pack_v_api_from_flat(QV[:, j].clone(), O, S, Pseg) for j in range(mV) ]

    # Precompute J v_j
    Y_list = [ bm.analytic_jvp_from_cache(cache, v_api, out_dim=None) for v_api in V_list ]
    if O == 1:
        # ensure (B,) for contraction with A of shape (B,)
        Y_list = [ Y.reshape(B) for Y in Y_list ]

    # Build bilinear forms
    L = torch.zeros(mA, mV, dtype=x.dtype)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        g = bm.analytic_vjp_from_cache(cache, A, out_dim=None)  # (S*Pseg,) or (O,S*Pseg)
        for j, (v_api, Yj) in enumerate(zip(V_list, Y_list)):
            # Left: <A, J v_j>
            L[i, j] = (A * Yj).sum()
            # Right: <J^T A, v_j>
            R[i, j] = (g * v_api).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------- single-output adjoint audit (out_dim=o) ----------

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[2])   # single-output mode meaningful when O>1
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_jvp_vjp_bilinear_adjoint_single_output(Nx, O, S, B):
    torch.manual_seed(1)
    _, bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    cache = _build_bm_cache(bm, x, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    o = 0
    mA = min(B, 6)
    mV = min(S * Pseg, 8)

    # Orthonormal A_i restricted to output o
    QA = _orthonormal_columns(B, mA, x.dtype, x.device)   # (B, mA)
    A_list = [ QA[:, i].clone().reshape(B) for i in range(mA) ]  # each (B,)

    # Orthonormal v_j in the o-th output block (shape (S*Pseg,))
    QV = _orthonormal_columns(S * Pseg, mV, x.dtype, x.device)  # (S*Pseg, mV)
    V_list = [ QV[:, j].clone().reshape(S * Pseg) for j in range(mV) ]

    # Precompute J v_j in single-output mode
    Y_list = [ bm.analytic_jvp_from_cache(cache, v_o, out_dim=o).reshape(B) for v_o in V_list ]

    L = torch.zeros(mA, mV, dtype=x.dtype)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        A_full = torch.zeros(B, O, dtype=x.dtype)
        A_full[:, o] = A
        g_full = bm.analytic_vjp_from_cache(cache, A_full, out_dim=None)  # (O,S*Pseg)
        g_o = g_full[o]                                                   # (S*Pseg,)

        for j, (v_o, Yj) in enumerate(zip(V_list, Y_list)):
            L[i, j] = (A * Yj).sum()
            R[i, j] = (g_o * v_o).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Single-output adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"
