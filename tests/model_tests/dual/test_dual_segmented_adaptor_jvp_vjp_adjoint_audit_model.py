# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

torch.set_default_dtype(torch.float64)


def _mk_dual(*, nx: int, nmid: int, nout: int, num_segments: int, device: str = "cpu"):
    kw = dict(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device=device,
        num_segments=num_segments,
        seg_width=1,
    )
    m0 = nestynet.nets.NestyNet_Model(Nout_size=nmid, Nx_size=nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=nout, Nx_size=nmid, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(num_segments, device=device, dtype=torch.long))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(num_segments, device=device, dtype=torch.long))
    return DualSegmentedAdaptor(s0, s1)


def _build_cache(dual: DualSegmentedAdaptor, x: torch.Tensor):
    y = torch.zeros(x.shape[0], dual.O, dtype=x.dtype, device=x.device)
    return dual.build_cache((x, y))


def _orthonormal_columns(n: int, m: int, dtype: torch.dtype, device: torch.device):
    x = torch.randn(n, m, dtype=dtype, device=device)
    q, _ = torch.linalg.qr(x, mode="reduced")
    return q[:, :m]


@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("nx", [2, 3])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_dual_jvp_vjp_bilinear_adjoint_full(num_segments, nx, batch_size):
    torch.manual_seed(314159)
    nmid, nout = 3, 2

    dual = _mk_dual(nx=nx, nmid=nmid, nout=nout, num_segments=num_segments)
    x = torch.randn(batch_size, nx)
    cache = _build_cache(dual, x)

    p = dual.num_parameters()
    o = dual.O

    mA = min(batch_size * o, 8)
    mV = min(p, 8)

    qa = _orthonormal_columns(batch_size * o, mA, x.dtype, x.device)
    qv = _orthonormal_columns(p, mV, x.dtype, x.device)

    a_list = [qa[:, i].clone().reshape(batch_size, o) for i in range(mA)]
    v_list = [qv[:, j].clone().reshape(p) for j in range(mV)]
    y_list = [dual.jvp(cache, vj, out_dim=None) for vj in v_list]  # (B, O)

    lhs = torch.zeros(mA, mV, o, dtype=x.dtype, device=x.device)
    rhs = torch.zeros_like(lhs)

    for i, a in enumerate(a_list):
        g = dual.vjp(cache, a, out_dim=None)  # (O, P): one row per output
        for j, (vj, yj) in enumerate(zip(v_list, y_list)):
            lhs[i, j] = (a * yj).sum(dim=0)             # per-output <a_o, J_o v>
            rhs[i, j] = torch.einsum("op,p->o", g, vj)  # per-output <J_o^T a_o, v>

    diff = lhs - rhs
    tol = 1e-12 * (1.0 + float(lhs.norm()))
    assert diff.norm() <= tol, (
        f"Adjoint mismatch (full): ||L-R||={float(diff.norm())}, ||L||={float(lhs.norm())}"
    )


@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("nx", [2, 3])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("a_shape", ["B", "B1"])
def test_dual_jvp_vjp_bilinear_adjoint_slice(num_segments, nx, batch_size, a_shape):
    torch.manual_seed(271828)
    nmid, nout = 3, 2

    dual = _mk_dual(nx=nx, nmid=nmid, nout=nout, num_segments=num_segments)
    x = torch.randn(batch_size, nx)
    cache = _build_cache(dual, x)

    p = dual.num_parameters()
    o = dual.O

    mA = min(batch_size, 6)
    mV = min(p, 8)

    qa = _orthonormal_columns(batch_size, mA, x.dtype, x.device)
    qv = _orthonormal_columns(p, mV, x.dtype, x.device)

    a_base_list = [qa[:, i].clone().reshape(batch_size) for i in range(mA)]
    v_list = [qv[:, j].clone().reshape(p) for j in range(mV)]

    for k in range(o):
        y_list = [dual.jvp(cache, vj, out_dim=k).reshape(batch_size) for vj in v_list]
        lhs = torch.zeros(mA, mV, dtype=x.dtype, device=x.device)
        rhs = torch.zeros_like(lhs)

        for i, a_base in enumerate(a_base_list):
            a_in = a_base.reshape(batch_size, 1) if a_shape == "B1" else a_base
            g = dual.vjp(cache, a_in, out_dim=k).reshape(-1)  # (P,)
            for j, (vj, yj) in enumerate(zip(v_list, y_list)):
                lhs[i, j] = (a_base * yj).sum()
                rhs[i, j] = (g * vj).sum()

        diff = lhs - rhs
        tol = 1e-12 * (1.0 + float(lhs.norm()))
        assert diff.norm() <= tol, (
            f"Adjoint mismatch (slice k={k}, a_shape={a_shape}): "
            f"||L-R||={float(diff.norm())}, ||L||={float(lhs.norm())}"
        )
