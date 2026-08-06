# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_dual_segmented_adaptor_higher_order_adjoint_audit.py
#
# Higher-order adjoint audits for DualSegmentedAdaptor:
#   1) Full Hessian (matrix-weighted):  <W, H_x(Jθ·v)>  ==  < (∂/∂θ)<W,H_x(f)>, v >
#   2) Trace / weighted-trace:          <w, tr_x H_x(Jθ·v)>  ==  < ∂/∂θ [ Σ_b w_b <W, H_x(f_b)> ], v >
#
# Notes:
#   * Dual adaptor is scalar-output (O=1).
#   * v is provided to analytic calls in stage-major OSTP, so we map TSOP→OSTP.
#   * For the trace audit, cache['W'] (3D or 4D) is honored by both sides.
#
import pytest
import torch

import nestynet
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)

# ---------- helpers ----------

def _mk_models(Nx, O0, num_segments, device="cpu"):
    """
    stage0: (Nx -> O0)
    stage1: (O0 -> 1)
    dual  : stage0 | stage1 (flattened)
    """
    from nestynet.adaptors.adaptors import SegmentedAdaptor
    from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

    kw = dict(model_base_name="G_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=num_segments)

    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=1,  Nx_size=O0, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(m1.base_model.num_segments))
    dual = DualSegmentedAdaptor(s0, s1)
    return s0, s1, dual

def _build_cache(dual, x):
    y = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
    return dual.build_cache((x, y))

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]

def _orthonormal_W_list(B, Nx, mW, dtype, device):
    """
    Build mW per-sample-orthonormal weight matrices W_i ∈ R^{B×1×Nx×Nx}.
    For each sample b, the set {W_i[b]} is Frobenius-orthonormal.
    """
    assert mW <= Nx * Nx
    Q_per_b = []
    for _ in range(B):
        Qb = _orthonormal_columns(Nx * Nx, mW, dtype, device)  # (Nx^2, mW)
        Q_per_b.append(Qb)
    W_list = []
    for i in range(mW):
        mats = [Q_per_b[b][:, i].reshape(Nx, Nx) for b in range(B)]
        Wi = torch.stack(mats, dim=0).unsqueeze(1).contiguous()  # (B,1,Nx,Nx)
        W_list.append(Wi)
    return W_list

# ---------- 1) Full Hessian JVP/VJP adjoint audit ----------

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_dual_full_hessian_jvp_vjp_adjoint(num_segments, O0, Nx, B):
    torch.manual_seed(7001)
    _, _, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Prepare composite TSOP↔OSTP mapping for vector conversions
    seg_all = torch.arange(dual.stage0.base_model.num_segments, device=x.device, dtype=torch.long)
    dual.base_model.build_global_map_for_all_segments(seg_all, seg_all.numel())

    # Dimensions and test set sizes
    ps = list(dual.parameters())
    P = sum(p.numel() for p in ps)
    mV = min(P, 6)
    mW = min(Nx * Nx, 4)  # keep runtime modest but nontrivial

    # Orthonormal parameter directions (TSOP), map to OSTP for analytic
    QV = _orthonormal_columns(P, mV, x.dtype, x.device)  # (P, mV)
    V_tsop_list = [ QV[:, j].clone().reshape(P) for j in range(mV) ]
    V_ostp_list = [ tsop_to_ostp(v_tsop, dual.base_model) for v_tsop in V_tsop_list ]

    # Orthonormal W_i per-sample in Frobenius sense
    W_list = _orthonormal_W_list(B, Nx, mW, x.dtype, x.device)

    # Precompute H(Jθ·v_j) once
    HJv_list = [ dual.grad_grad_analytic_jvp_from_cache(cache, v_ostp)  # (B,1,Nx,Nx)
                 for v_ostp in V_ostp_list ]

    # Assemble bilinear forms
    L = torch.zeros(mW, mV, dtype=x.dtype, device=x.device)
    R = torch.zeros_like(L)
    for i, W4 in enumerate(W_list):
        row = dual.grad_grad_analytic_vjp_from_cache(cache, W4)   # (1,P) OSTP
        row = row.reshape(-1)
        for j, HJv in enumerate(HJv_list):
            L[i, j] = (HJv * W4).sum()                            # Σ_b <W,HJv>
            R[i, j] = (row * V_ostp_list[j]).sum()

    diff = L - R
    tol = 1e-11 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"[Full Hessian adjoint] ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------- 2) Trace / weighted-trace JVP/VJP adjoint audit ----------

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("W_mode", ["none", "3d", "4d"])  # affects cache['W']
@pytest.mark.parametrize("w_dim", [1, 2])  # 1→(B,), 2→(B,1)
def test_dual_trace_hessian_jvp_vjp_adjoint(num_segments, O0, Nx, B, W_mode, w_dim):
    torch.manual_seed(7002)
    _, _, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Composite mapping for TSOP↔OSTP
    seg_all = torch.arange(dual.stage0.base_model.num_segments, device=x.device, dtype=torch.long)
    dual.base_model.build_global_map_for_all_segments(seg_all, seg_all.numel())

    # Optionally provide a projection W in the cache (used by both sides)
    if W_mode == "none":
        if "W" in cache: del cache["W"]
    elif W_mode == "3d":
        cache["W"] = torch.randn(B, Nx, Nx, dtype=x.dtype, device=x.device)
    elif W_mode == "4d":
        cache["W"] = torch.randn(B, 1, Nx, Nx, dtype=x.dtype, device=x.device)
    else:
        raise ValueError(W_mode)

    # Parameter directions
    ps = list(dual.parameters())
    P = sum(p.numel() for p in ps)
    mV = min(P, 6)
    QV = _orthonormal_columns(P, mV, x.dtype, x.device)
    V_tsop_list = [ QV[:, j].clone().reshape(P) for j in range(mV) ]
    V_ostp_list = [ tsop_to_ostp(v_tsop, dual.base_model) for v_tsop in V_tsop_list ]

    # Orthonormal weights w_i across batch (for good conditioning)
    mW = min(B if B > 0 else 1, 4)
    if mW == 0: mW = 1
    QA = _orthonormal_columns(B, mW, x.dtype, x.device)  # (B, mW)
    w_list = []
    for i in range(mW):
        w = QA[:, i].clone()
        if w_dim == 2: w = w.reshape(B, 1)
        w_list.append(w)

    # Precompute S_v = tr_x H_x(Jθ·v)
    S_list = [ dual.grad_grad_trace_analytic_jvp_from_cache(cache, v_ostp)  # (B,1)
               for v_ostp in V_ostp_list ]

    # Assemble bilinear forms
    L = torch.zeros(mW, mV, dtype=x.dtype, device=x.device)
    R = torch.zeros_like(L)
    for i, w_in in enumerate(w_list):
        row = dual.grad_grad_trace_analytic_vjp_from_cache(cache, w_in)  # (1,P) OSTP
        row = row.reshape(-1)
        for j, S_v in enumerate(S_list):
            L[i, j] = (S_v.reshape(B) * w_list[i].reshape(B)).sum()      # Σ_b w_b * S_b
            R[i, j] = (row * V_ostp_list[j]).sum()

    diff = L - R
    tol = 1e-11 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"[Trace Hessian adjoint] ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"
