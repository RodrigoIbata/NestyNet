# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor, SequentialAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _mk_segmented(*, Nx, O, num_segments):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=O,
        Nx_size=Nx,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_sequential():
    num_segments = 4
    return SequentialAdaptor(
        _mk_segmented(Nx=2, O=2, num_segments=num_segments),
        _mk_segmented(Nx=2, O=2, num_segments=num_segments),
    )


def _flatten_tsop(params, grads):
    return torch.cat(
        [(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)],
        dim=0,
    )


def _projected_trace_with_graph(seq, x, Q, out_dim):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = seq(x_req)[:, out_dim : out_dim + 1]
        g = torch.autograd.grad(
            f.sum(), x_req, create_graph=True, retain_graph=True
        )[0]

        if Q.dim() == 4:
            Q_use = Q[:, out_dim] if Q.size(1) != 1 else Q[:, 0]
        else:
            Q_use = Q

        F = torch.einsum("bji,bj->bi", Q_use, g)

        div_terms = []
        for i in range(x.shape[1]):
            dFi_dx = torch.autograd.grad(
                F[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]
            div_terms.append(dFi_dx[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _sequential_trace_jacobian_ostp_from_autograd(seq, x, Q, out_dim):
    S = _projected_trace_with_graph(seq, x, Q, out_dim)
    rows = []

    for b in range(S.shape[0]):
        row_parts = []
        for st in seq._seq_stages:
            if isinstance(st, SegmentedAdaptor):
                params = list(st.base_model.parameters())
                grads = torch.autograd.grad(S[b, 0], params, retain_graph=True, allow_unused=True)
                row_parts.append(tsop_to_ostp(_flatten_tsop(params, grads), st.base_model))
            else:
                params = list(st.parameters())
                grads = torch.autograd.grad(S[b, 0], params, retain_graph=True, allow_unused=True)
                row_parts.append(_flatten_tsop(params, grads))
        rows.append(torch.cat(row_parts, dim=0))

    return torch.stack(rows, dim=0)


def _weighted_gram(J, w):
    return torch.einsum("b,bi,bj->ij", w, J, J), torch.einsum("b,bi->i", w, J * J)


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_sequential_projected_trace_matches_autograd(projection_mode):
    torch.manual_seed(913)

    seq = _mk_sequential()
    x = torch.randn(2, 2)
    y = torch.zeros(2, 2, dtype=x.dtype, device=x.device)
    cache = seq.build_cache((x, y))

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        Q = torch.randn(x.shape[0], 2, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    sample_weights = torch.rand(x.shape[0], 2, dtype=x.dtype, device=x.device)
    cache["trace_projection"] = Q.clone()
    cache["sample_weights"] = sample_weights.clone()

    P = seq.num_parameters()
    v = torch.randn(P, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], 2, dtype=x.dtype, device=x.device)

    val_all = seq.grad_grad_trace_from_cache(cache, out_dim=None)
    jvp_all = seq.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None)
    vjp_all = seq.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim=None)
    H_all = seq.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
    d_all = seq.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)

    assert val_all.shape == (x.shape[0], 2)
    assert jvp_all.shape == (x.shape[0], 2)
    assert vjp_all.shape == (2, P)
    assert H_all.shape == (2, P, P)
    assert d_all.shape == (2, P)

    for out_dim in range(2):
        S_ref = _projected_trace_with_graph(seq, x, Q, out_dim).reshape(-1)
        J_ref = _sequential_trace_jacobian_ostp_from_autograd(seq, x, Q, out_dim)
        H_ref, d_ref = _weighted_gram(J_ref, sample_weights[:, out_dim])

        val_one = seq.grad_grad_trace_from_cache(cache, out_dim=out_dim).reshape(-1)
        jvp_one = seq.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=out_dim).reshape(-1)
        vjp_one = seq.grad_grad_trace_analytic_vjp_from_cache(cache, w[:, out_dim], out_dim=out_dim).reshape(-1)
        H_one = seq.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=out_dim).squeeze(0)
        d_one = seq.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=out_dim).reshape(-1)

        assert torch.allclose(val_all[:, out_dim], S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(val_one, S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_all[:, out_dim], J_ref.matmul(v), atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_one, J_ref.matmul(v), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_all[out_dim], J_ref.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_one, J_ref.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(d_all[out_dim], d_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(d_one, d_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_all[out_dim], H_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_one, H_ref, atol=1e-10, rtol=0.0)
