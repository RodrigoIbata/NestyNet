# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.concatenation_adaptors import ConcatAdaptor, IdentityAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp
from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

torch.set_default_dtype(torch.float64)


def _mk_segmented_pair(*, nx: int, nmid: int, nout: int, num_segments: int, seg_width: int = 1):
    kw = dict(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        seg_width=seg_width,
    )
    m0 = nestynet.nets.NestyNet_Model(Nout_size=nmid, Nx_size=nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=nout, Nx_size=nmid, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(num_segments))
    return s0, s1


def _flatten_tsop(params, grads):
    return torch.cat(
        [(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)],
        dim=0,
    )


def _tsop_to_dual_stage_ostp(dual: DualSegmentedAdaptor, grad_tsop: torch.Tensor) -> torch.Tensor:
    p0_tsop = sum(p.numel() for p in dual._stage0.base_model.parameters())
    g0 = tsop_to_ostp(grad_tsop[:p0_tsop], dual._stage0.base_model)
    g1 = tsop_to_ostp(grad_tsop[p0_tsop:], dual._stage1.base_model)
    return torch.cat([g0, g1], dim=0)


def _autograd_forward_param_jacobian_ostp(dual: DualSegmentedAdaptor, x: torch.Tensor) -> torch.Tensor:
    params = list(dual.parameters())
    f = dual.forward(x)
    bsz, out_dim = f.shape
    rows = []
    for b in range(bsz):
        row_b = []
        for o in range(out_dim):
            grads = torch.autograd.grad(f[b, o], params, retain_graph=True, allow_unused=True)
            grad_tsop = _flatten_tsop(params, grads)
            row_b.append(_tsop_to_dual_stage_ostp(dual, grad_tsop))
        rows.append(torch.stack(row_b, dim=0))
    return torch.stack(rows, dim=0)


def _autograd_laplacian_per_output(dual: DualSegmentedAdaptor, x: torch.Tensor) -> torch.Tensor:
    x_req = x.detach().requires_grad_(True)
    f = dual.forward(x_req)
    bsz, out_dim = f.shape
    nx = x.shape[1]
    laps = []
    for o in range(out_dim):
        g = torch.autograd.grad(f[:, o].sum(), x_req, create_graph=True, retain_graph=True)[0]
        diag_terms = []
        for i in range(nx):
            hi = torch.autograd.grad(g[:, i].sum(), x_req, retain_graph=True)[0]
            diag_terms.append(hi[:, i])
        laps.append(torch.stack(diag_terms, dim=-1).sum(dim=-1))
    return torch.stack(laps, dim=1)


def test_dual_single_output_matches_autograd():
    torch.manual_seed(0)
    nx, nmid, nout, num_segments, bsz = 3, 2, 1, 2, 2

    s0, s1 = _mk_segmented_pair(
        nx=nx, nmid=nmid, nout=nout, num_segments=num_segments, seg_width=1
    )
    dual = DualSegmentedAdaptor(s0, s1)

    x = torch.randn(bsz, nx)
    y = torch.zeros(bsz, nout, dtype=x.dtype)
    cache = dual.build_cache((x, y))

    # Residual Jacobian convention: J_r = -J_f
    j_f = _autograd_forward_param_jacobian_ostp(dual, x)
    j_r_ref = -j_f
    assert torch.allclose(dual.jacobian(cache), j_r_ref, atol=1e-10, rtol=0.0)

    v = torch.randn(dual.P, dtype=x.dtype)
    jvp_ref = torch.einsum("bop,p->bo", j_r_ref, v)
    assert torch.allclose(dual.jvp(cache, v), jvp_ref, atol=1e-10, rtol=0.0)

    params = list(dual.parameters())
    f = dual.forward(x)
    w = torch.randn(bsz, nout, dtype=x.dtype)
    grads = torch.autograd.grad((w[:, 0] * f[:, 0]).sum(), params, retain_graph=True, allow_unused=True)
    g_ref = -_tsop_to_dual_stage_ostp(dual, _flatten_tsop(params, grads))
    assert torch.allclose(dual.vjp(cache, w).reshape(-1), g_ref, atol=1e-10, rtol=0.0)

    wk = torch.randn(bsz, dtype=x.dtype)
    grads_k = torch.autograd.grad((wk * f[:, 0]).sum(), params, retain_graph=True, allow_unused=True)
    g_k_ref = -_tsop_to_dual_stage_ostp(dual, _flatten_tsop(params, grads_k))
    assert torch.allclose(dual.vjp(cache, wk, out_dim=0).reshape(-1), g_k_ref, atol=1e-10, rtol=0.0)

    j_flat = j_r_ref.reshape(bsz * nout, dual.P)
    h_ref = j_flat.t().matmul(j_flat)
    assert torch.allclose(dual.dense(cache), h_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(dual.diag(cache), h_ref.diag(), atol=1e-10, rtol=0.0)

    trace_ref = _autograd_laplacian_per_output(dual, x)
    trace_an = dual.grad_grad_trace_from_cache(cache)
    assert trace_an.shape == trace_ref.shape
    assert torch.allclose(trace_an, trace_ref, atol=1e-8, rtol=0.0)

    trace_0 = dual.grad_grad_trace_from_cache(cache, out_dim=0)
    assert trace_0.shape == (bsz, 1)
    assert torch.allclose(trace_0[:, 0], trace_ref[:, 0], atol=1e-8, rtol=0.0)


def test_dual_first_order_matches_autograd():
    torch.manual_seed(1)
    nx, nmid, nout, num_segments, bsz = 3, 2, 2, 2, 2

    s0, s1 = _mk_segmented_pair(nx=nx, nmid=nmid, nout=nout, num_segments=num_segments, seg_width=1)
    dual = DualSegmentedAdaptor(s0, s1)

    x = torch.randn(bsz, nx)
    y = torch.zeros(bsz, nout, dtype=x.dtype)
    cache = dual.build_cache((x, y))

    # Residual Jacobian convention: J_r = -J_f
    j_f = _autograd_forward_param_jacobian_ostp(dual, x)
    j_r_ref = -j_f

    j_an = dual.jacobian(cache)
    assert torch.allclose(j_an, j_r_ref, atol=1e-10, rtol=0.0)

    v = torch.randn(dual.P, dtype=x.dtype)
    jvp_ref = torch.einsum("bop,p->bo", j_r_ref, v)
    assert torch.allclose(dual.jvp(cache, v), jvp_ref, atol=1e-10, rtol=0.0)

    out_k = 1
    jvp_k_ref = torch.einsum("bp,p->b", j_r_ref[:, out_k, :], v)
    assert torch.allclose(dual.jvp(cache, v, out_dim=out_k), jvp_k_ref, atol=1e-10, rtol=0.0)

    params = list(dual.parameters())
    f = dual.forward(x)
    w = torch.randn(bsz, nout, dtype=x.dtype)
    g_rows = dual.vjp(cache, w)
    for o in range(nout):
        s = (w[:, o] * f[:, o]).sum()
        grads = torch.autograd.grad(s, params, retain_graph=True, allow_unused=True)
        g_ref = -_tsop_to_dual_stage_ostp(dual, _flatten_tsop(params, grads))
        assert torch.allclose(g_rows[o], g_ref, atol=1e-10, rtol=0.0)

    wk = torch.randn(bsz, dtype=x.dtype)
    g_k = dual.vjp(cache, wk, out_dim=out_k).reshape(-1)
    s_k = (wk * f[:, out_k]).sum()
    grads_k = torch.autograd.grad(s_k, params, retain_graph=True, allow_unused=True)
    g_k_ref = -_tsop_to_dual_stage_ostp(dual, _flatten_tsop(params, grads_k))
    assert torch.allclose(g_k, g_k_ref, atol=1e-10, rtol=0.0)

    j_flat = j_r_ref.reshape(bsz * nout, dual.P)
    h_ref = j_flat.t().matmul(j_flat)
    assert torch.allclose(dual.dense(cache), h_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(dual.diag(cache), h_ref.diag(), atol=1e-10, rtol=0.0)

    j_k = j_r_ref[:, out_k, :]
    h_k_ref = j_k.t().matmul(j_k)
    assert torch.allclose(dual.dense(cache, out_dim=out_k), h_k_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(dual.diag(cache, out_dim=out_k), h_k_ref.diag(), atol=1e-10, rtol=0.0)


def test_dual_trace_matches_autograd():
    torch.manual_seed(2)
    nx, nmid, nout, num_segments, bsz = 3, 2, 2, 2, 2

    s0, s1 = _mk_segmented_pair(nx=nx, nmid=nmid, nout=nout, num_segments=num_segments, seg_width=1)
    dual = DualSegmentedAdaptor(s0, s1)

    x = torch.randn(bsz, nx)
    y = torch.zeros(bsz, nout, dtype=x.dtype)
    cache = dual.build_cache((x, y))

    trace_ref = _autograd_laplacian_per_output(dual, x)  # (B,O), forward semantics
    trace_an = dual.grad_grad_trace_from_cache(cache)
    assert trace_an.shape == trace_ref.shape
    assert torch.allclose(trace_an, trace_ref, atol=1e-8, rtol=0.0)

    for o in range(nout):
        trace_o = dual.grad_grad_trace_from_cache(cache, out_dim=o)
        assert trace_o.shape == (bsz, 1)
        assert torch.allclose(trace_o[:, 0], trace_ref[:, o], atol=1e-8, rtol=0.0)


def test_dual_with_concat_stage0_dense_diag_smoke():
    torch.manual_seed(3)
    nx, nmid, nout, num_segments, bsz = 3, 3, 1, 2, 4

    kw = dict(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        seg_width=1,
    )
    m0 = nestynet.nets.NestyNet_Model(Nout_size=nmid, Nx_size=nx, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(num_segments))
    concat0 = ConcatAdaptor([IdentityAdaptor(), s0])

    m1 = nestynet.nets.NestyNet_Model(Nout_size=nout, Nx_size=nx + nmid, **kw)
    s1 = SegmentedAdaptor(m1, segments=torch.arange(num_segments))
    dual = DualSegmentedAdaptor(concat0, s1)

    x = torch.randn(bsz, nx)
    y = torch.randn(bsz, nout)
    cache = dual.build_cache((x, y))

    J = dual.jacobian(cache)
    H = dual.dense(cache)
    d = dual.diag(cache)

    assert J.shape == (bsz, nout, dual.P)
    assert H.shape == (dual.P, dual.P)
    assert d.shape == (dual.P,)
    assert torch.isfinite(H).all()
    assert torch.isfinite(d).all()
