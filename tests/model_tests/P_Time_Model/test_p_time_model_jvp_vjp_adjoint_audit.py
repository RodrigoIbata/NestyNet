# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_p_time_model_jvp_vjp_adjoint_audit.py
#
# Adjoint audit for function-level JVP/VJP of P_Time_Model:
#   <A, J v>  ==  <J^T A, v>
# using only the analytic primitives:
#   - analytic_jvp_from_cache
#   - analytic_vjp_from_cache
#
# Notes:
#   * P_Time_Model is single-output (O=1). JVP returns (B,1) -> contract vs (B,) after reshape.
#   * P_Time_Model requires all segments to be active for proper normalization.
#   * Parameter block geometry comes from P_Time_Model cache: Pseg depends on time_basis_dim.
#
import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED = 42
TIME_BASIS = 2

# ---------- helpers ----------

def _mk_model(Nx, O, S, device="cpu"):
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

def _geom_from_cache(cache):
    O, Nx, S = cache["O"], cache["Nx"], cache["S"]
    Pseg = cache["Pseg"]
    Ptot = O * S * Pseg                  # O is 1 in P_Time_Model
    return O, Nx, S, Pseg, Ptot

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]

def _pack_v_api_from_flat(v_flat, O, S, Pseg):
    # P_Time_Model supports (S*Pseg,) or (1, S*Pseg); we use the 1-D variant.
    return v_flat.view(S * Pseg)

# ---------- adjoint audit (single-output) ----------

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])      # P_Time_Model is single-output
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_jvp_vjp_bilinear_adjoint_p_time_model(Nx, O, S, B):
    torch.manual_seed(SEED)
    bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S) and O == 1

    mA = min(B, 6)                       # columns in output space
    mV = min(Ptot, 8)                    # columns in parameter space

    # Orthonormal A_i in output space (size B since O=1)
    QA = _orthonormal_columns(B, mA, x.dtype, x.device)     # (B, mA)
    A_list = [ QA[:, i].clone().reshape(B) for i in range(mA) ]  # each (B,)

    # Orthonormal v_j in parameter space, pack to API shape
    QV = _orthonormal_columns(Ptot, mV, x.dtype, x.device)  # (S*Pseg, mV)
    V_list = [ _pack_v_api_from_flat(QV[:, j].clone(), O, S, Pseg) for j in range(mV) ]

    # Precompute Y_j = J v_j (reshape to (B,) for inner products)
    Y_list = [ bm.analytic_jvp_from_cache(cache, v_api, out_dim=None).reshape(B) for v_api in V_list ]

    # Bilinear forms
    L = torch.zeros(mA, mV, dtype=x.dtype, device=x.device)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        g = bm.analytic_vjp_from_cache(cache, A, out_dim=None).reshape(-1)  # (S*Pseg,)
        for j, (v_api, Yj) in enumerate(zip(V_list, Y_list)):
            L[i, j] = (A * Yj).sum()          # <A, J v_j>
            R[i, j] = (g * v_api).sum()       # <J^T A, v_j>

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------- single-output adjoint audit (out_dim=0, verifies API consistency) ----------

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])      # P_Time_Model is single-output, so out_dim=0 is the only option
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_jvp_vjp_bilinear_adjoint_single_output(Nx, O, S, B):
    """
    For P_Time_Model (O=1), this verifies that out_dim=0 produces consistent results.
    Since O=1, this should be equivalent to out_dim=None, but we test it explicitly
    to ensure API consistency with G_Model.
    """
    torch.manual_seed(SEED + 1)
    bm, seg = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    o = 0  # The first (and only) output for P_Time_Model
    mA = min(B, 6)
    mV = min(S * Pseg, 8)

    # Orthonormal A_i restricted to output o (which is the only output)
    QA = _orthonormal_columns(B, mA, x.dtype, x.device)   # (B, mA)
    A_list = [ QA[:, i].clone().reshape(B) for i in range(mA) ]  # each (B,)

    # Orthonormal v_j in the o-th output block (shape (S*Pseg,))
    QV = _orthonormal_columns(S * Pseg, mV, x.dtype, x.device)  # (S*Pseg, mV)
    V_list = [ QV[:, j].clone().reshape(S * Pseg) for j in range(mV) ]

    # Precompute J v_j in single-output mode (out_dim=0)
    Y_list = [ bm.analytic_jvp_from_cache(cache, v_o, out_dim=o).reshape(B) for v_o in V_list ]

    L = torch.zeros(mA, mV, dtype=x.dtype)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        # For single-output model, construct A_full with support only on column o=0
        A_full = torch.zeros(B, O, dtype=x.dtype)
        A_full[:, o] = A
        g_full = bm.analytic_vjp_from_cache(cache, A_full, out_dim=None)  # (S*Pseg,) for O=1
        g_o = g_full.reshape(-1)  # Ensure it's (S*Pseg,)

        for j, (v_o, Yj) in enumerate(zip(V_list, Y_list)):
            L[i, j] = (A * Yj).sum()
            R[i, j] = (g_o * v_o).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Single-output adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"
