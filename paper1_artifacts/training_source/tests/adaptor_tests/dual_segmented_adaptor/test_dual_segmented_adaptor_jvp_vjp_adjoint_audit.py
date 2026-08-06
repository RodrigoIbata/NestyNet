# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_dual_segmented_adaptor_jvp_vjp_adjoint_audit.py
#
# Adjoint audit for function-level JVP/VJP of DualSegmentedAdaptor:
#   <A, J v>  ==  <J^T A, v>
# using only the adaptor's analytic primitives:
#   - analytic_jvp_from_cache  (== jvp)
#   - analytic_vjp_from_cache  (== vjp)
#
# Notes:
#   * Dual adaptor is scalar-output (O=1), so JVP returns (B,1) and we
#     contract against A shaped either (B,) or (B,1).
#   * v must be provided in stage-major OSTP. We generate a TSOP vector
#     then map it to OSTP via dual.base_model tsop_to_ostp().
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

# ---------- adjoint audit (scalar-output) ----------

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("A_shape", ["B", "B1"])   # (B,) vs (B,1)
def test_dual_jvp_vjp_bilinear_adjoint(Nx, O0, num_segments, B, A_shape):
    torch.manual_seed(2025)
    _, _, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Prepare composite TSOP↔OSTP mapping once
    seg_all = torch.arange(dual.stage0.base_model.num_segments, device=x.device, dtype=torch.long)
    dual.base_model.build_global_map_for_all_segments(seg_all, seg_all.numel())

    # Dimensions
    P = dual.num_parameters()

    # Sizes of test sets (small but well-conditioned)
    mA = min(B, 6)
    mV = min(P, 8)

    # Orthonormal A_i in output-space (B,)
    QA = _orthonormal_columns(B, mA, x.dtype, x.device)  # (B, mA)
    A_list = []
    for i in range(mA):
        a = QA[:, i].clone()               # (B,)
        if A_shape == "B1":
            a = a.reshape(B, 1)
        else:
            a = a.reshape(B)
        A_list.append(a)

    # Orthonormal v_j in parameter space; provide to analytic as OSTP
    QV = _orthonormal_columns(P, mV, x.dtype, x.device)  # (P, mV) in TSOP indexing
    V_tsop_list = [ QV[:, j].clone().reshape(P) for j in range(mV) ]
    V_ostp_list = [ tsop_to_ostp(v_tsop, dual.base_model) for v_tsop in V_tsop_list ]

    # Precompute Y_j = J v_j (B,1), reshape to (B,) for contraction when needed
    Y_list = [ dual.analytic_jvp_from_cache(cache, v_ostp, out_dim=None) for v_ostp in V_ostp_list ]
    Y_flat_list = [ y.reshape(B) for y in Y_list ]  # safe because O=1

    # Build bilinear forms
    L = torch.zeros(mA, mV, dtype=x.dtype)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        g_row = dual.analytic_vjp_from_cache(cache, A, out_dim=None).reshape(-1)  # (P,) in OSTP
        for j, yj in enumerate(Y_flat_list):
            L[i, j] = (A.reshape(B) * yj).sum()
            R[i, j] = (g_row * V_ostp_list[j]).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"
