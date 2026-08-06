# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.concatenation_adaptors import CatAdaptor, ConcatAdaptor, IdentityAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _mk_segmented(*, Nx, O, num_segments=5):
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


def _as_output_matrix(t):
    return t.unsqueeze(-1) if t.ndim == 1 else t


def _as_row_matrix(t):
    return t.unsqueeze(0) if t.ndim == 1 else t


def _as_hessian_batch(t):
    return t.unsqueeze(0) if t.ndim == 2 else t


def _flatten_tsop(params, grads):
    return torch.cat(
        [(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)],
        dim=0,
    )


def _projected_trace_with_graph(model, x, Q, out_dim):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = model(x_req)[:, out_dim : out_dim + 1]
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


def _concat_trace_jacobian_ostp_from_autograd(concat, x, Q, out_dim):
    S = _projected_trace_with_graph(concat, x, Q, out_dim)
    params = list(concat._main.base_model.parameters())
    y_main = torch.zeros(x.shape[0], concat._main.base_model.Nout_size, dtype=x.dtype, device=x.device)
    main_cache = concat._main.build_cache((x, y_main))
    P_out = int(main_cache["S"] * main_cache["Pseg"])
    start = int(concat._prange(concat.build_cache((x, torch.zeros(x.shape[0], 4, dtype=x.dtype, device=x.device))))[0])
    rows = []

    for b in range(S.shape[0]):
        grads = torch.autograd.grad(
            S[b, 0], params, retain_graph=True, allow_unused=True
        )
        g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), concat._main.base_model)
        if out_dim < start or out_dim >= start + int(concat._main.base_model.Nout_size):
            rows.append(g_ostp.new_zeros(P_out))
        else:
            local = int(out_dim - start)
            rows.append(g_ostp[local * P_out : (local + 1) * P_out])

    return torch.stack(rows, dim=0)


def _concat_trace_global_jacobian_ostp_from_autograd(concat, x, Q, out_dim):
    S = _projected_trace_with_graph(concat, x, Q, out_dim)
    params = list(concat._main.base_model.parameters())
    rows = []

    for b in range(S.shape[0]):
        grads = torch.autograd.grad(
            S[b, 0], params, retain_graph=True, allow_unused=True
        )
        rows.append(tsop_to_ostp(_flatten_tsop(params, grads), concat._main.base_model))

    return torch.stack(rows, dim=0)


def _cat_trace_jacobian_ostp_from_autograd(cat, x, Q, out_dim):
    S = _projected_trace_with_graph(cat, x, Q, out_dim)
    params_by_leaf = [list(leaf.base_model.parameters()) for leaf in cat.leaf]
    flat_params = [p for params in params_by_leaf for p in params]
    rows = []

    for b in range(S.shape[0]):
        grads = torch.autograd.grad(
            S[b, 0], flat_params, retain_graph=True, allow_unused=True
        )
        g_parts = []
        off = 0
        for leaf, params in zip(cat.leaf, params_by_leaf):
            leaf_grads = grads[off : off + len(params)]
            off += len(params)
            g_parts.append(tsop_to_ostp(_flatten_tsop(params, leaf_grads), leaf.base_model))
        rows.append(torch.cat(g_parts, dim=0))

    return torch.stack(rows, dim=0)


def _weighted_gram(J, w):
    return torch.einsum("b,bi,bj->ij", w, J, J), torch.einsum("b,bi->i", w, J * J)


def _run_projected_trace_checks(wrapper, cache, x, Q, sample_weights, global_jacobian_fn, row_jacobian_fn, row_width):
    O = int(cache["O"])
    P_global = int(wrapper.num_parameters())
    v = torch.randn(P_global, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], O, dtype=x.dtype, device=x.device)

    cache["trace_projection"] = Q.clone()
    cache["sample_weights"] = sample_weights.clone()

    val_all = _as_output_matrix(wrapper.grad_grad_trace_from_cache(cache, out_dim=None))
    jvp_all = _as_output_matrix(wrapper.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None))
    vjp_all = _as_row_matrix(wrapper.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim=None))
    H_all = _as_hessian_batch(wrapper.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None))
    d_all = _as_row_matrix(wrapper.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None))

    assert val_all.shape == (x.shape[0], O)
    assert jvp_all.shape == (x.shape[0], O)
    assert vjp_all.shape == (O, row_width)
    assert H_all.shape == (O, row_width, row_width)
    assert d_all.shape == (O, row_width)

    for out_dim in range(O):
        S_ref = _projected_trace_with_graph(wrapper, x, Q, out_dim).reshape(-1)
        J_global = global_jacobian_fn(wrapper, x, Q, out_dim)
        J_row = row_jacobian_fn(wrapper, x, Q, out_dim)
        H_ref, d_ref = _weighted_gram(J_row, sample_weights[:, out_dim])

        val_one = wrapper.grad_grad_trace_from_cache(cache, out_dim=out_dim).reshape(-1)
        jvp_one = wrapper.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=out_dim).reshape(-1)
        vjp_one = wrapper.grad_grad_trace_analytic_vjp_from_cache(cache, w[:, out_dim], out_dim=out_dim).reshape(-1)
        H_one = _as_hessian_batch(wrapper.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=out_dim)).squeeze(0)
        d_one = _as_row_matrix(wrapper.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)).reshape(-1)

        assert torch.allclose(val_all[:, out_dim], S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(val_one, S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_all[:, out_dim], J_global.matmul(v), atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_one, J_global.matmul(v), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_all[out_dim], J_row.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_one, J_row.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(d_all[out_dim], d_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(d_one, d_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_all[out_dim], H_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_one, H_ref, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_concat_trace_contract_matches_autograd(projection_mode):
    torch.manual_seed(811)

    x = torch.randn(2, 2)
    seg = _mk_segmented(Nx=2, O=2, num_segments=6)
    concat = ConcatAdaptor([IdentityAdaptor(), seg])

    y = torch.zeros(x.shape[0], 4, dtype=x.dtype, device=x.device)
    cache = concat.build_cache((x, y))

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        Q = torch.randn(x.shape[0], 4, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    sample_weights = torch.rand(x.shape[0], 4, dtype=x.dtype, device=x.device)
    _run_projected_trace_checks(
        concat,
        cache,
        x,
        Q,
        sample_weights,
        _concat_trace_global_jacobian_ostp_from_autograd,
        _concat_trace_jacobian_ostp_from_autograd,
        row_width=int(cache["S"] * cache["Pseg"]),
    )


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_cat_trace_contract_matches_autograd(projection_mode):
    torch.manual_seed(812)

    x = torch.randn(2, 2)
    seg0 = _mk_segmented(Nx=2, O=2, num_segments=4)
    seg1 = _mk_segmented(Nx=2, O=1, num_segments=5)
    cat = CatAdaptor([seg0, seg1])

    y = torch.zeros(x.shape[0], 3, dtype=x.dtype, device=x.device)
    cache = cat.build_cache((x, y))

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        Q = torch.randn(x.shape[0], 3, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    sample_weights = torch.rand(x.shape[0], 3, dtype=x.dtype, device=x.device)
    _run_projected_trace_checks(
        cat,
        cache,
        x,
        Q,
        sample_weights,
        _cat_trace_jacobian_ostp_from_autograd,
        _cat_trace_jacobian_ostp_from_autograd,
        row_width=int(cat.num_parameters()),
    )
