# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# Adjoint audit for function-level JVP/VJP of LeapfrogStepAdaptor:
#     <A, Jθ v> == <Jθ^T A, v>
# using analytic primitives:
#   - jvp(cache, vθ, out_dim=None|k)      with vθ ∈ R^P  (parameter-space)
#   - vjp(cache, A,  out_dim=None|k)      FULL: (O,P); SLICE: (1,P)
#
# Notes
# -----
# * FULL (out_dim=None): vjp returns (O,P). Sum over outputs to get a single (P,) row.
# * SLICE (out_dim=k):   vjp returns (1,P) already.
# * Paramless: P==0 → vjp FULL returns shape (O,0); SLICE returns (1,0).
# * State-flow in the paramless case is tested via grad(cache) (state Jacobian).

import pytest
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor

torch.set_default_dtype(torch.float64)

# ---------- helpers ------------------------------------------------------------

def _mk_leapfrog(d, num_segments, h=1e-2, device="cpu", trainable=True):
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1, Nx_size=d,
        num_segments=num_segments,
        model_scale=1.0,
        dtype=torch.float64, device=device
    )
    segs = torch.arange(net.base_model.num_segments, device=device, dtype=torch.long)
    pot  = SegmentedAdaptor(net, segments=segs)
    return LeapfrogStepAdaptor(pot, h, trainable=trainable)

def _build_cache(model, z):
    B, I = z.shape
    y = torch.zeros(B, I, dtype=z.dtype, device=z.device)  # same (B, 2d) shape as output
    return model.build_cache((z, y))

def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]


# ---------- FULL (no out_dim): A ∈ R^{B×O} ------------------------------------

@pytest.mark.parametrize("num_segments", [1, 2, 3])
@pytest.mark.parametrize("d", [1, 2])               # spatial dim → output O=2*d
@pytest.mark.parametrize("B", [1, 3])
def test_leapfrogstep_jvp_vjp_bilinear_adjoint_full(num_segments, d, B):
    torch.manual_seed(424242)

    device = "cpu"
    model  = _mk_leapfrog(d, num_segments, h=1e-2, device=device, trainable=True)

    # Random batch of states z = [q, p]
    z = torch.randn(B, 2*d, dtype=torch.float64, device=device)
    cache = _build_cache(model, z)

    P = model.num_parameters()
    O = 2 * d
    assert P > 0, "LeapfrogStepAdaptor must be trainable (P>0) for this audit."

    # Orthonormal A_i in R^{B×O}
    mA = min(B * O, 8)
    QA = _orthonormal_columns(B * O, mA, z.dtype, z.device)
    A_list = [QA[:, i].clone().reshape(B, O) for i in range(mA)]

    # Orthonormal parameter directions in OSTP, v_j ∈ R^P
    mV = min(P, 8)
    QV = _orthonormal_columns(P, mV, z.dtype, z.device)
    v_list = [QV[:, j].clone().reshape(P) for j in range(mV)]

    # Precompute Y_j = Jθ v_j ∈ R^{B×O}
    Y_list = [model.jvp(cache, vj) for vj in v_list]

    L = torch.zeros(mA, mV, dtype=z.dtype, device=z.device)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        # vjp returns (O,P). Sum over outputs to get a single (P,)
        g_op = model.vjp(cache, A)     # (O,P), batch-aggregated
        g    = g_op.sum(dim=0)         # (P,)
        for j, (vj, Yj) in enumerate(zip(v_list, Y_list)):
            L[i, j] = (A * Yj).sum()
            R[i, j] = (g * vj).sum()

    diff = L - R
    tol = 1e-12 * (1.0 + float(L.norm()))
    assert diff.norm() <= tol, \
        f"Adjoint mismatch (FULL): ||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"


# ---------- SLICE (with out_dim): A ∈ R^{B} or (B,1) --------------------------

@pytest.mark.parametrize("num_segments", [1, 2, 3])
@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("A_shape", ["B", "B1"])  # test both (B,) and (B,1)
def test_leapfrogstep_jvp_vjp_bilinear_adjoint_slice(num_segments, d, B, A_shape):
    torch.manual_seed(515253)

    device = "cpu"
    model  = _mk_leapfrog(d, num_segments, h=1e-2, device=device, trainable=True)

    z = torch.randn(B, 2*d, dtype=torch.float64, device=device)
    cache = _build_cache(model, z)

    P = model.num_parameters()
    O = 2 * d
    assert P > 0

    # Orthonormal parameter directions in OSTP
    mV = min(P, 8)
    QV = _orthonormal_columns(P, mV, z.dtype, z.device)
    v_list = [QV[:, j].clone().reshape(P) for j in range(mV)]

    # For each output slice k, audit the bilinear identity
    for k in range(O):
        # Orthonormal A_i in R^{B}
        mA = min(B, 6)
        QA = _orthonormal_columns(B, mA, z.dtype, z.device)
        A_list = []
        for i in range(mA):
            a = QA[:, i].clone()  # (B,)
            if A_shape == "B1":
                a = a.reshape(B, 1)
            A_list.append(a)

        # Precompute y_j = (Jθ v_j)[:, k]  (B,)
        Y_list = [model.jvp(cache, vj, out_dim=k).reshape(B) for vj in v_list]

        L = torch.zeros(mA, mV, dtype=z.dtype, device=z.device)
        R = torch.zeros_like(L)

        for i, A in enumerate(A_list):
            # vjp for a single output column returns (1,P)
            g = model.vjp(cache, A, out_dim=k).reshape(-1)  # (P,)
            for j, (vj, yj) in enumerate(zip(v_list, Y_list)):
                L[i, j] = (A.reshape(B) * yj).sum()
                R[i, j] = (g * vj).sum()

        diff = L - R
        tol = 1e-12 * (1.0 + float(L.norm()))
        assert diff.norm() <= tol, \
            f"Adjoint mismatch (SLICE, k={k}, A_shape={A_shape}): " \
            f"||L-R||={float(diff.norm())}, ||L||={float(L.norm())}"


# ---------- Paramless (trainable=False) invariants -----------------------------

def test_leapfrogstep_paramless_shapes_and_state_flow():
    torch.manual_seed(171717)

    d, B, device = 2, 3, "cpu"
    model  = _mk_leapfrog(d, num_segments=2, h=1e-2, device=device, trainable=False)

    z = torch.randn(B, 2*d, dtype=torch.float64, device=device)
    cache = _build_cache(model, z)

    # No trainable parameters in this stage
    assert model.num_parameters() == 0

    # vjp FULL returns (O, 0), SLICE returns (1, 0)
    O = 2 * d
    A_full = torch.randn(B, O, dtype=z.dtype, device=z.device)
    g_full = model.vjp(cache, A_full)        # expect (O,0)
    assert g_full.shape == (O, 0) and g_full.numel() == 0

    for k in range(O):
        a = torch.randn(B, dtype=z.dtype, device=z.device)
        gk = model.vjp(cache, a, out_dim=k)  # expect (1,0)
        assert gk.shape == (1, 0) and gk.numel() == 0

    # State-flow must still function: use explicit state Jacobian
    Jx = model.grad(cache)                   # (B, O, I), I = 2d
    I  = 2 * d
    vin = torch.randn(B, I, dtype=z.dtype, device=z.device)
    Y = torch.einsum('boi,bi->bo', Jx, vin)
    assert Y.shape == (B, O)
