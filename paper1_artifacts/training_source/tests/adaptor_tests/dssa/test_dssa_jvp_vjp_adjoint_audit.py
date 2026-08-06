# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# (c) 2025 Rodrigo Ibata
#
# Adjoint audit for function-level JVP/VJP of
# DynamicsStageSequentialAdaptor (DSSA):
#     <A, J v> == <J^T A, v>
# using analytic primitives:
#   - jvp(cache, v, out_dim=None|k)
#   - vjp(cache, A, out_dim=None|k)
#
# Notes
# -----
# * Only stage 0 is trainable (as per DSSA contract). We build a conveyor
#   of LeapfrogStepAdaptor stages with stage 0 trainable and later stages frozen.
# * DSSA expects parameter vectors in **OSTP** externally; we generate v in OSTP.
# * FULL mode: A ∈ R^{B×O}; DSSA.vjp returns a single (1,P) row (it sums over O).
# * SLICE mode: A ∈ R^{B} or (B,1) with out_dim=k; vjp returns a single (1,P).
#
import pytest
import torch

import nestynet
from nestynet.adaptors import DynamicsStageSequentialAdaptor, SegmentedAdaptor
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor

torch.set_default_dtype(torch.float64)

# ---------- helpers ------------------------------------------------------------

def _mk_dssa(d, num_segments, num_steps, h=1e-2, device="cpu"):
    """
    Build a DSSA with one trainable stage (0) and (num_steps-1) frozen stages.
    Stage 0: LeapfrogStepAdaptor(potential, h, trainable=True)
    Later stages: LeapfrogStepAdaptor(..., trainable=False)
    Output size O = 2*d.
    """
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=d,
        num_segments=num_segments,
        model_scale=1.0,
        dtype=torch.float64,
        device=device
    )
    segs = torch.arange(net.base_model.num_segments, device=device, dtype=torch.long)
    pot  = SegmentedAdaptor(net, segments=segs)

    stages = [LeapfrogStepAdaptor(pot, h, trainable=True)]
    for _ in range(max(0, num_steps - 1)):
        stages.append(LeapfrogStepAdaptor(pot, h, trainable=False))

    return DynamicsStageSequentialAdaptor(*stages)


def _build_cache(model, z):
    """
    DSSA.build_cache expects (x, y). Here x=z (B, 2d), y is zeros of shape (B, 2d).
    """
    B, I = z.shape
    y = torch.zeros(B, I, dtype=z.dtype, device=z.device)
    return model.build_cache((z, y))


def _orthonormal_columns(n, m, dtype, device):
    X = torch.randn(n, m, dtype=dtype, device=device)
    Q, _ = torch.linalg.qr(X, mode='reduced')
    return Q[:, :m]


# ---------- FULL (no out_dim): A ∈ R^{B×O} ------------------------------------

@pytest.mark.parametrize("num_segments", [1, 2, 3])
@pytest.mark.parametrize("d", [1, 2])               # spatial dim → output O=2*d
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("num_steps", [1, 2, 3])    # number of conveyor stages
def test_dssa_jvp_vjp_bilinear_adjoint_full(num_segments, d, B, num_steps):
    torch.manual_seed(314159)

    device = "cpu"
    model  = _mk_dssa(d, num_segments, num_steps, h=1e-2, device=device)

    # Random batch of states z = [x, v]
    z = torch.randn(B, 2*d, dtype=torch.float64, device=device)
    cache = _build_cache(model, z)

    P = model.num_parameters()
    O = 2 * d
    assert P > 0, "Stage-0 must be trainable (P>0) for this audit."

    # Orthonormal A_i in R^{B×O}
    mA = min(B * O, 8)
    QA = _orthonormal_columns(B * O, mA, z.dtype, z.device)
    A_list = [QA[:, i].clone().reshape(B, O) for i in range(mA)]

    # Orthonormal parameter directions v_j in OSTP (external space)
    mV = min(P, 8)
    QV = _orthonormal_columns(P, mV, z.dtype, z.device)
    v_list = [QV[:, j].clone().reshape(P) for j in range(mV)]

    # Precompute Y_j = J v_j (B,O)
    Y_list = [model.jvp(cache, vj, out_dim=None) for vj in v_list]

    # Bilinear forms
    L = torch.zeros(mA, mV, dtype=z.dtype, device=z.device)
    R = torch.zeros_like(L)

    for i, A in enumerate(A_list):
        # DSSA.vjp sums across outputs internally → returns (1,P)
        g = model.vjp(cache, A, out_dim=None).reshape(-1)  # (P,)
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
@pytest.mark.parametrize("num_steps", [1, 2, 3])
@pytest.mark.parametrize("A_shape", ["B", "B1"])  # test both (B,) and (B,1)
def test_dssa_jvp_vjp_bilinear_adjoint_slice(num_segments, d, B, num_steps, A_shape):
    torch.manual_seed(271828)

    device = "cpu"
    model  = _mk_dssa(d, num_segments, num_steps, h=1e-2, device=device)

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

        # Precompute Y_j = (J v_j)[:, k]  (B,)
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
