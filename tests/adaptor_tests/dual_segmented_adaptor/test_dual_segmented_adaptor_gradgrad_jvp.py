# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_dual_segmented_adaptor_gradgrad_jvp.py
#
# Audits for DualSegmentedAdaptor.grad_grad_analytic_jvp_from_cache:
#   (A) Bilinear adjoint against grad_grad_analytic_vjp_from_cache:
#         <A, Jv> == <VJP(A), v>
#   (B) Finite-difference validation on a tiny case.
#
import pytest
import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

torch.set_default_dtype(torch.float64)

# ---------------- helpers ----------------

def _mk_models(Nx, O0, num_segments):
    kw = dict(model_base_name='G_Model', model_scale=1.0,
              dtype=torch.float64, device='cpu', num_segments=num_segments)
    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=1,  Nx_size=O0, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(m1.base_model.num_segments))
    dual = DualSegmentedAdaptor(s0, s1)
    return s0, s1, dual

def _build_cache(dual, x):
    with torch.no_grad():
        y = dual(x)
    return dual.build_cache((x, y))

def _geom_stage(cache_stage):
    K = cache_stage["K"]                       # (O, Nx_in, W) or (O, Nx_in, W, S)
    O, Nx_in, W = K.shape[0], K.shape[1], K.shape[2]
    S = K.shape[3] if K.dim()==4 else 1
    Pseg = W + W + W*Nx_in
    Ptot = O * S * Pseg
    return O, Nx_in, W, S, Pseg, Ptot

def _geom_dual(cache):
    O0, Nx_in0, W0, S0, Pseg0, P0 = _geom_stage(cache['stage0'])
    O1, Nx_in1, W1, S1, Pseg1, P1 = _geom_stage(cache['stage1'])
    assert Nx_in1 == O0   # stage-1 input is stage-0 output
    return (O0, S0, Pseg0, P0), (O1, S1, Pseg1, P1), (Nx_in0,)

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]

def _canon_hess_out(Y, B, Nx):
    # Dual returns scalar output; expect (B,Nx,Nx) or (B,1,Nx,Nx)
    if Y.dim()==4:
        assert Y.shape[1] == 1
        return Y[:, 0]
    return Y

# ---------------- (A) bilinear adjoint: <A, Jv> == <VJP(A), v> ----------------

@pytest.mark.parametrize("num_segments", [1,2])
@pytest.mark.parametrize("O0", [1,2])
@pytest.mark.parametrize("Nx", [2,3])
@pytest.mark.parametrize("B", [1,3])
def test_dual_gradgrad_jvp_vjp_bilinear_adjoint(num_segments, O0, Nx, B):
    torch.manual_seed(0)
    s0, s1, dual = _mk_models(Nx, O0, num_segments)

    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    (O0_c, S0, Pseg0, P0), (O1_c, S1, Pseg1, P1), (Nx_c,) = _geom_dual(cache)
    assert O0_c == O0 and Nx_c == Nx and O1_c == 1
    Ptot = P0 + P1

    # Orthonormal symmetric A_i in Hessian space (B,Nx,Nx)
    mA = min(B*Nx*Nx, 8)
    QA = _orthonormal_columns(B*Nx*Nx, mA, x.dtype, x.device)  # flattened basis
    A_list = []
    for i in range(mA):
        Ai = QA[:, i].clone().reshape(B, Nx, Nx)
        Ai = 0.5 * (Ai + Ai.transpose(-1, -2))                 # symmetrize
        A_list.append(Ai)

    # Orthonormal parameter directions v_j in stage-major OSTP
    mV = min(Ptot, 8)
    Qv = _orthonormal_columns(Ptot, mV, x.dtype, x.device)
    v_list = [ Qv[:, j].clone().reshape(-1) for j in range(mV) ]

    # Precompute J v_j (B,Nx,Nx)
    Y_list = [ _canon_hess_out(dual.grad_grad_analytic_jvp_from_cache(cache, vj, out_dim=None), B, Nx)
            for vj in v_list ]

    # symmetrize to kill tiny antisymmetric numerical noise
    Y_list = [ 0.5 * (Y + Y.transpose(-1, -2)) for Y in Y_list ]

    # Bilinear forms
    L = torch.zeros(mA, mV, dtype=x.dtype)  # via JVP
    R = torch.zeros_like(L)                 # via VJP

    for i, A in enumerate(A_list):
        g = dual.grad_grad_analytic_vjp_from_cache(cache, A, out_dim=None)  # (1, Ptot)
        for j, (vj, Yj) in enumerate(zip(v_list, Y_list)):
            L[i, j] = (A * Yj).sum()
            R[i, j] = (g.reshape(-1) * vj).sum()

    diff = L - R
    tol = 1e-7 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, f"Adjoint mismatch: ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"

# ---------------- (B) finite-difference spot check on a tiny case ----------------

# @pytest.mark.parametrize("num_segments", [1])
# def test_dual_gradgrad_jvp_finite_difference(num_segments):
#     torch.manual_seed(1)
#     Nx, O0, B = 2, 2, 1
#     s0, s1, dual = _mk_models(Nx, O0, num_segments)

#     x0 = torch.randn(Nx)
#     x = x0.unsqueeze(0)
#     cache = _build_cache(dual, x)

#     (O0_c, S0, Pseg0, P0), (O1_c, S1, Pseg1, P1), _ = _geom_dual(cache)
#     Ptot = P0 + P1

#     # Small random direction in OSTP
#     v = torch.randn(Ptot, dtype=x.dtype) * 1e-3

#     # Analytic JVP
#     Jv_an = _canon_hess_out(dual.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=None), B, Nx)

#     # Finite-difference JVP by perturbing parameters in TSOP per stage
#     eps = 1e-6

#     # Split v into stage-0 / stage-1 OSTP blocks, map each to TSOP
#     v0_ostp, v1_ostp = v[:P0], v[P0:]
#     v0_tsop = ostp_to_tsop(v0_ostp, s0.base_model)
#     v1_tsop = ostp_to_tsop(v1_ostp, s1.base_model)

#     ps0 = list(s0.base_model.parameters())
#     ps1 = list(s1.base_model.parameters())
#     p0_save = [p.detach().clone() for p in ps0]
#     p1_save = [p.detach().clone() for p in ps1]

#     def set_params(ps, psave, v_tsop, sign):
#         cursor = 0
#         for p, p0 in zip(ps, psave):
#             n = p.numel()
#             p.data = p0 + sign * eps * v_tsop[cursor:cursor+n].reshape(p.shape)
#             cursor += n

#     def H_of_current_params(x0_vec):
#         # Hessian wrt input of scalar output f(x) = dual(x)[...,0] summed over batch
#         def f_scalar(z):
#             return dual(z.unsqueeze(0)).sum()
#         return torch.autograd.functional.hessian(f_scalar, x0_vec, create_graph=False)

#     # +eps
#     set_params(ps0, p0_save, v0_tsop, +1.0)
#     set_params(ps1, p1_save, v1_tsop, +1.0)
#     H_plus = H_of_current_params(x0)

#     # -eps
#     set_params(ps0, p0_save, v0_tsop, -1.0)
#     set_params(ps1, p1_save, v1_tsop, -1.0)
#     H_minus = H_of_current_params(x0)

#     # restore
#     for p, p0 in zip(ps0, p0_save): p.data = p0
#     for p, p0 in zip(ps1, p1_save): p.data = p0

#     Jv_fd = (H_plus - H_minus) / (2 * eps)   # (Nx,Nx)

#     # Compare (B=1)
#     assert torch.allclose(Jv_an[0], Jv_fd, atol=5e-6, rtol=1e-5), \
#         f"FD mismatch: max|Δ|={float((Jv_an[0]-Jv_fd).abs().max())}"
