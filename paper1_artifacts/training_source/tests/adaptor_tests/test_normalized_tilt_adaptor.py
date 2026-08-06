# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import (
    DiagonalGaussianLogEnvelope,
    NormalizedTiltAdaptor,
    SegmentedAdaptor,
)
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _flatten_tsop(params, grads):
    return torch.cat(
        [(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)],
        dim=0,
    )


def _mk_normalized_tilt(*, Nx=2, num_segments=4, block_size_target=1, envelope=None):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=Nx,
    )
    with torch.no_grad():
        for p in model.base_model.parameters():
            p.mul_(0.05)

    segmented = SegmentedAdaptor(
        model,
        segments=torch.arange(model.base_model.num_segments),
        block_size_target=block_size_target,
    )
    norm_points = torch.tensor(
        [
            [-0.8, -0.6],
            [-0.4, 0.2],
            [0.0, 0.0],
            [0.3, -0.5],
            [0.7, 0.4],
        ],
        dtype=torch.float64,
    )
    norm_weights = torch.tensor([0.25, 0.15, 0.35, 0.10, 0.40], dtype=torch.float64)
    return NormalizedTiltAdaptor(
        segmented,
        norm_points=norm_points,
        norm_weights=norm_weights,
        mass_target=1.0e-2,
        envelope=envelope,
        full_block=None,
    )


def _mk_time_normalized_tilt(*, Nx=2, num_segments=2):
    model = nestynet.nets.NestyNet_Model(
        "P_Time_Model",
        Nout_size=1,
        Nx_size=Nx,
        num_segments=num_segments,
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        time_basis_dim=2,
        t_center=0.0,
        t_scale=1.0,
    )
    with torch.no_grad():
        for p in model.base_model.parameters():
            p.mul_(0.05)

    segmented = SegmentedAdaptor(
        model,
        segments=torch.arange(model.base_model.num_segments),
        block_size_target=1,
    )
    norm_points = torch.tensor(
        [
            [-0.6, -0.4],
            [-0.1, 0.0],
            [0.2, -0.3],
            [0.5, 0.4],
        ],
        dtype=torch.float64,
    )
    norm_weights = torch.tensor([0.2, 0.35, 0.15, 0.3], dtype=torch.float64)
    return NormalizedTiltAdaptor(
        segmented,
        norm_points=norm_points,
        norm_weights=norm_weights,
        mass_target=5.0e-3,
        full_block=None,
    )


def _value_jacobian_ostp_from_autograd(wrapper, x, t=None):
    params = list(wrapper.provider.base_model.parameters())
    f = wrapper(x, t) if t is not None else wrapper(x)
    rows = []
    for b in range(f.shape[0]):
        grads = torch.autograd.grad(f[b, 0], params, retain_graph=True, allow_unused=True)
        rows.append(tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model))
    return torch.stack(rows, dim=0)


def _grad_jacobian_ostp_from_autograd(wrapper, x):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = wrapper(x_req)[:, 0:1]
        g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]
        params = list(wrapper.provider.base_model.parameters())
        rows = []
        for b in range(x.shape[0]):
            row = []
            for n in range(x.shape[1]):
                grads = torch.autograd.grad(g[b, n], params, retain_graph=True, allow_unused=True)
                row.append(tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model))
            rows.append(torch.stack(row, dim=0))
        return torch.stack(rows, dim=0)


def _projected_trace_with_graph(wrapper, x, Q):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = wrapper(x_req)[:, 0:1]
        g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]
        F = torch.einsum("bij,bj->bi", Q, g)
        div_terms = []
        for i in range(x.shape[1]):
            dFi_dx = torch.autograd.grad(F[:, i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            div_terms.append(dFi_dx[:, i])
        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _projected_trace_jacobian_ostp_from_autograd(wrapper, x, Q):
    S = _projected_trace_with_graph(wrapper, x, Q)
    params = list(wrapper.provider.base_model.parameters())
    rows = []
    for b in range(S.shape[0]):
        grads = torch.autograd.grad(S[b, 0], params, retain_graph=True, allow_unused=True)
        rows.append(tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model))
    return torch.stack(rows, dim=0)


def _tgrad_jacobian_ostp_from_autograd(wrapper, x, t):
    with torch.enable_grad():
        t_req = t.detach().requires_grad_(True)
        f = wrapper(x, t_req)
        dt = torch.autograd.grad(f[:, 0].sum(), t_req, create_graph=True, retain_graph=True)[0]
        params = list(wrapper.provider.base_model.parameters())
        rows = []
        for b in range(x.shape[0]):
            grads = torch.autograd.grad(dt[b], params, retain_graph=True, allow_unused=True)
            rows.append(tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model))
        return torch.stack(rows, dim=0)


def _segment_param_indices(segments, Pseg):
    idx = []
    for s in torch.as_tensor(segments, dtype=torch.long).reshape(-1):
        start = int(s.item()) * int(Pseg)
        idx.append(torch.arange(start, start + int(Pseg), dtype=torch.long))
    return torch.cat(idx, dim=0)


def test_normalized_tilt_mass_and_value_ops_match_autograd():
    torch.manual_seed(2051)

    wrapper = _mk_normalized_tilt()
    x = 0.2 * torch.randn(3, 2)
    y = torch.zeros(3, 1, dtype=x.dtype, device=x.device)
    cache = wrapper.build_cache((x, y))

    norm_mass = torch.sum(
        wrapper.norm_weights[:, None] * wrapper(wrapper.norm_points.to(dtype=x.dtype, device=x.device))
    )
    assert torch.allclose(norm_mass, x.new_tensor(wrapper.mass_target), atol=1e-12, rtol=0.0)

    ess = wrapper.effective_sample_size(cache)
    assert float(ess) >= 1.0
    assert float(ess) <= float(wrapper.norm_points.shape[0]) + 1e-12

    P_out = int(cache["S"] * cache["Pseg"])
    v = torch.randn(P_out, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], dtype=x.dtype, device=x.device)

    J_ref = _value_jacobian_ostp_from_autograd(wrapper, x)[:, :P_out]

    J_an = wrapper.analytic_jacobian_from_cache(cache, out_dim=None)[:, 0]
    Jv_an = wrapper.analytic_jvp_from_cache(cache, v, out_dim=None).reshape(-1)
    JTw_an = wrapper.analytic_vjp_from_cache(cache, w, out_dim=None).reshape(-1)

    assert torch.allclose(J_an, J_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(Jv_an, J_ref.matmul(v), atol=1e-10, rtol=0.0)
    assert torch.allclose(JTw_an, J_ref.t().matmul(w), atol=1e-10, rtol=0.0)


def test_normalized_tilt_local_pde_ops_match_autograd():
    torch.manual_seed(2052)

    envelope = DiagonalGaussianLogEnvelope(center=torch.zeros(2), precision_diag=torch.tensor([0.8, 1.3]))
    wrapper = _mk_normalized_tilt(envelope=envelope)
    blk = next(wrapper.blocks(block_size=2))

    x = 0.15 * torch.randn(2, 2)
    y = torch.zeros(2, 1, dtype=x.dtype, device=x.device)
    cache = wrapper.build_cache((x, y), segments=blk["segments"])
    Q = 0.2 * torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    cache["trace_projection"] = Q.unsqueeze(1)

    grad_an = wrapper.grad(cache, out_dim=None)[:, 0]
    H_an = wrapper.grad_grad(cache, out_dim=None)[:, 0]
    tr_an = wrapper.grad_grad_trace_from_cache(cache, out_dim=None).reshape(-1)

    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = wrapper(x_req)[:, 0:1]
        grad_ref = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]

        rows = []
        for j in range(x.shape[1]):
            Hj = torch.autograd.grad(grad_ref[:, j].sum(), x_req, create_graph=True, retain_graph=True)[0]
            rows.append(Hj.unsqueeze(-2))
        H_ref = torch.cat(rows, dim=-2)
        tr_ref = torch.einsum("bij,bij->b", Q, H_ref)

    assert torch.allclose(grad_an, grad_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(H_an, H_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(tr_an, tr_ref, atol=1e-10, rtol=0.0)

    P_out = int(cache["S"] * cache["Pseg"])
    v = torch.randn(P_out, dtype=x.dtype, device=x.device)
    probe = torch.randn_like(x)
    idx = _segment_param_indices(blk["segments"], cache["Pseg"]).to(x.device)

    J_ref = _value_jacobian_ostp_from_autograd(wrapper, x)[:, idx]
    G_ref = _grad_jacobian_ostp_from_autograd(wrapper, x)[..., idx]
    T_ref = _projected_trace_jacobian_ostp_from_autograd(wrapper, x, Q)[:, idx]

    J_an = wrapper.analytic_jacobian_from_cache(cache, out_dim=None)[:, 0]
    gJv_an = wrapper.grad_analytic_jvp_from_cache(cache, v, out_dim=None)[:, 0]
    gJTw_an = wrapper.grad_analytic_vjp_from_cache(cache, probe, out_dim=None).reshape(-1)
    tJv_an = wrapper.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None).reshape(-1)

    assert torch.allclose(J_an, J_ref, atol=1e-10, rtol=0.0)
    assert torch.allclose(gJv_an, torch.einsum("bnp,p->bn", G_ref, v), atol=1e-10, rtol=0.0)
    assert torch.allclose(gJTw_an, torch.einsum("bnp,bn->p", G_ref, probe), atol=1e-10, rtol=0.0)
    assert torch.allclose(tJv_an, T_ref.matmul(v), atol=1e-10, rtol=0.0)


def test_normalized_tilt_time_conditioned_ops_match_autograd():
    torch.manual_seed(2053)

    wrapper = _mk_time_normalized_tilt()
    x = 0.15 * torch.randn(2, 2)
    t = 0.2 * torch.randn(2, dtype=x.dtype, device=x.device)
    y = torch.zeros(2, 1, dtype=x.dtype, device=x.device)
    cache = wrapper.build_cache((x, t, y))

    M = wrapper.norm_points.shape[0]
    x_rep = wrapper.norm_points.to(dtype=x.dtype, device=x.device).unsqueeze(0).expand(x.shape[0], M, x.shape[1]).reshape(-1, x.shape[1])
    t_rep = t.reshape(-1, 1).expand(x.shape[0], M).reshape(-1)
    vals = wrapper(x_rep, t_rep).reshape(x.shape[0], M, 1)
    norm_mass = torch.sum(wrapper.norm_weights.view(1, M, 1) * vals, dim=1).reshape(-1)
    assert torch.allclose(norm_mass, x.new_full((x.shape[0],), wrapper.mass_target), atol=1e-12, rtol=0.0)

    ess = wrapper.effective_sample_size(cache)
    assert ess.shape == (x.shape[0],)
    assert torch.all(ess >= 1.0)
    assert torch.all(ess <= float(M) + 1e-12)

    P_out = int(cache["S"] * cache["Pseg"])
    v = torch.randn(P_out, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], dtype=x.dtype, device=x.device)

    tgrad_ref = _tgrad_jacobian_ostp_from_autograd(wrapper, x, t)
    tgrad_an = wrapper.tgrad(cache).reshape(-1)
    jvp_an = wrapper.tgrad_analytic_jvp_from_cache(cache, v, out_dim=None).reshape(-1)
    vjp_an = wrapper.tgrad_analytic_vjp_from_cache(cache, w, out_dim=None).reshape(-1)

    with torch.enable_grad():
        t_req = t.detach().requires_grad_(True)
        f = wrapper(x, t_req)
        dt_ref = torch.autograd.grad(f[:, 0].sum(), t_req, create_graph=False)[0]

    assert wrapper.full_block
    assert torch.allclose(tgrad_an, dt_ref.reshape(-1), atol=1e-10, rtol=0.0)
    assert torch.allclose(jvp_an, tgrad_ref.matmul(v), atol=1e-10, rtol=0.0)
    assert torch.allclose(vjp_an, tgrad_ref.t().matmul(w), atol=1e-10, rtol=0.0)


def test_normalized_tilt_blocks_force_single_nonlinear_block_when_requested():
    wrapper = _mk_normalized_tilt(block_size_target=1)
    wrapper = NormalizedTiltAdaptor(
        wrapper.provider,
        norm_points=wrapper.norm_points,
        norm_weights=wrapper.norm_weights,
        mass_target=wrapper.mass_target,
        full_block=True,
    )

    inner_blocks = list(wrapper.provider.blocks())
    outer_blocks = list(wrapper.blocks())

    assert len(inner_blocks) > 1
    assert len(outer_blocks) == 1
    assert torch.is_tensor(outer_blocks[0]["linear_mask"])
    assert not outer_blocks[0]["linear_mask"].any()
