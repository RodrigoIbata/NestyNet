# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

# ---------- helpers ----------

def _mk_varpro(Nx, O, S, *, bias, lam, device="cpu"):
    kw = dict(model_scale=1.0, dtype=torch.float64, device=device, num_segments=S)
    net = nestynet.nets.NestyNet_Model(model_base_name='G_Model',Nout_size=O, Nx_size=Nx, **kw)
    seg = nestynet.adaptors.SegmentedAdaptor(net)
    vp  = nestynet.adaptors.VarProAdaptor(seg, bias=bias, lambda_reg=lam)
    return vp

def _build_cache_vp_once(vp, B, Nx, Ny):
    x = torch.randn(B, Nx)
    y = torch.randn(B, Ny)
    return vp.build_cache((x, y))

def _build_cache_vp_robust(vp, B, Nx, Ny, *, max_tries=8):
    # For lam=0 and B==p, random draws are almost surely full-rank,
    # but we guard against unlucky collinearity.
    last_err = None
    base_seed = torch.initial_seed()
    for t in range(max_tries):
        try:
            torch.manual_seed(base_seed + 1000 + t)
            return _build_cache_vp_once(vp, B, Nx, Ny)
        except Exception as e:
            msg = str(e).lower()
            if "singular" in msg or "cholesky" in msg or "not positive definite" in msg:
                last_err = e
                continue
            raise
    pytest.skip(f"H became singular repeatedly for lam=0 (B={B}). Last error: {last_err}")

def _geom_from_cache_vp(cache):
    O = int(cache["O"]); S = int(cache["S"]); Pseg = int(cache["Pseg"]); Ny = int(cache["y"].shape[1])
    P_loc = S * Pseg; P_full = O * P_loc; B = int(cache["x"].shape[0])
    return O, S, Pseg, P_loc, P_full, Ny, B

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]

# ---------- all-outputs adjoint audit ----------

def _valid_varpro_params():
    """Generate valid parameter combinations, excluding singular cases."""
    for S in [1, 2]:
        for O in [1, 2]:
            for Nx in [2, 3]:
                for Ny in [1, 2]:
                    for B in [1, 3]:
                        for bias in [False, True]:
                            for lam_mode in ["zero", "const", "callable"]:
                                # p = number of linear columns in X
                                p = O + (1 if bias else 0)
                                # Skip singular cases: lam=0 with B < p
                                if lam_mode == "zero" and B < p:
                                    continue
                                yield pytest.param(S, O, Nx, Ny, B, bias, lam_mode,
                                    id=f"S{S}-O{O}-Nx{Nx}-Ny{Ny}-B{B}-bias{bias}-{lam_mode}")

@pytest.mark.parametrize("S,O,Nx,Ny,B,bias,lam_mode", list(_valid_varpro_params()))
def test_varpro_jvp_vjp_bilinear_adjoint_all_outputs(S, O, Nx, Ny, B, bias, lam_mode):
    torch.manual_seed(123)

    # choose lambda
    if lam_mode=="zero":     lam = 0.0
    elif lam_mode=="const":  lam = 1e-3
    else:                    lam = (lambda H: 1e-4 * (H*H).sum())

    vp = _mk_varpro(Nx, O, S, bias=bias, lam=lam)

    # robust cache for lam=0; single pass otherwise
    if lam_mode == "zero":
        cache = _build_cache_vp_robust(vp, B, Nx, Ny, max_tries=8)
    else:
        cache = _build_cache_vp_once(vp, B, Nx, Ny)

    O_c, S_c, Pseg, P_loc, P_full, Ny_c, B_c = _geom_from_cache_vp(cache)
    assert (O_c, S_c, Ny_c, B_c) == (O, S, Ny, B)

    # Build orthonormal test sets
    mA = min(B*Ny, 6)
    mV = min(P_full, 8)

    QA = _orthonormal_columns(B*Ny, mA, torch.float64, "cpu")
    A_list = [ QA[:, i].clone().reshape(B, Ny) for i in range(mA) ]

    QV = _orthonormal_columns(P_full, mV, torch.float64, "cpu")
    V_full = [ QV[:, j].clone().reshape(P_full) for j in range(mV) ]
    V_api  = [ v.reshape(O, P_loc) for v in V_full ]

    # J v
    Y_list = []
    for v in V_full:
        Y = vp.jvp(cache, v, out_dim=None)
        if Y.dim()==1: Y = Y.unsqueeze(1)
        Y_list.append(Y)

    # bilinear forms
    L = torch.zeros(mA, mV, dtype=torch.float64)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        g = vp.vjp(cache, A, out_dim=None)          # (O, P_loc)
        for j, (v_api, Yj) in enumerate(zip(V_api, Y_list)):
            L[i, j] = (A * Yj).sum()
            R[i, j] = (g * v_api).sum()

    diff = L - R
    tol = 1e-10 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Adjoint mismatch (all outputs): ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------- single-output adjoint audit ----------

def _valid_varpro_params_single_output():
    """Generate valid parameter combinations for single-output test, excluding singular cases."""
    O = 2  # single-output mode meaningful when O>1
    for S in [1, 2]:
        for Nx in [2, 3]:
            for Ny in [1, 2]:
                for B in [1, 3]:
                    for bias in [False, True]:
                        for lam_mode in ["zero", "const", "callable"]:
                            # p = number of linear columns in X
                            p = O + (1 if bias else 0)
                            # Skip singular cases: lam=0 with B < p
                            if lam_mode == "zero" and B < p:
                                continue
                            yield pytest.param(S, O, Nx, Ny, B, bias, lam_mode,
                                id=f"S{S}-O{O}-Nx{Nx}-Ny{Ny}-B{B}-bias{bias}-{lam_mode}")

@pytest.mark.parametrize("S,O,Nx,Ny,B,bias,lam_mode", list(_valid_varpro_params_single_output()))
def test_varpro_jvp_vjp_bilinear_adjoint_single_output(S, O, Nx, Ny, B, bias, lam_mode):
    torch.manual_seed(456)

    if lam_mode=="zero":     lam = 0.0
    elif lam_mode=="const":  lam = 1e-3
    else:                    lam = (lambda H: 1e-4 * (H*H).sum())

    vp = _mk_varpro(Nx, O, S, bias=bias, lam=lam)

    if lam_mode == "zero":
        cache = _build_cache_vp_robust(vp, B, Nx, Ny, max_tries=8)
    else:
        cache = _build_cache_vp_once(vp, B, Nx, Ny)

    O_c, S_c, Pseg, P_loc, _, Ny_c, B_c = _geom_from_cache_vp(cache)
    assert (O_c, S_c, Ny_c, B_c) == (O, S, Ny, B)

    o = 0
    mA = min(B*Ny, 6)
    mV = min(P_loc, 8)

    QA = _orthonormal_columns(B*Ny, mA, torch.float64, "cpu")
    A_list = [ QA[:, i].clone().reshape(B, Ny) for i in range(mA) ]

    QV = _orthonormal_columns(P_loc, mV, torch.float64, "cpu")
    V_list = [ QV[:, j].clone().reshape(P_loc) for j in range(mV) ]

    Y_list = [ vp.jvp(cache, v_o, out_dim=o) for v_o in V_list ]
    Y_list = [ Y.unsqueeze(1) if Y.dim()==1 else Y for Y in Y_list ]

    L = torch.zeros(mA, mV, dtype=torch.float64)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        g_full = vp.vjp(cache, A, out_dim=None)     # (O, P_loc)
        g_o = g_full[o]
        for j, (v_o, Yj) in enumerate(zip(V_list, Y_list)):
            L[i, j] = (A * Yj).sum()
            R[i, j] = (g_o * v_o).sum()

    diff = L - R
    tol = 1e-10 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Adjoint mismatch (single output): ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"
