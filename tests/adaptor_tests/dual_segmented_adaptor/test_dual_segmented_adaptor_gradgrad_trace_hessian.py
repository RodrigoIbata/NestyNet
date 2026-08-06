# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _mk_models(Nx, O0, num_segments, device="cpu"):
    from nestynet.adaptors.adaptors import SegmentedAdaptor
    from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

    kw = dict(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device=device,
        num_segments=num_segments,
    )
    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=1, Nx_size=O0, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(m1.base_model.num_segments))
    return DualSegmentedAdaptor(s0, s1)


def _build_cache(dual, x):
    y = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
    return dual.build_cache((x, y))


def _flatten_tsop(ps, grads):
    rows = []
    for p, g in zip(ps, grads):
        rows.append((torch.zeros_like(p) if g is None else g).reshape(-1))
    return torch.cat(rows, dim=0)


def _weighted_hessian_contraction_with_graph(dual, x, W):
    """
    Compute per-sample S = <W, ∇²_x f> in (B,1) with a live autograd graph.
    """
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = dual(x_req)
        g = torch.autograd.grad(
            f.sum(), x_req, create_graph=True, retain_graph=True
        )[0]

        W_use = W.squeeze(1) if W.dim() == 4 else W
        F = torch.einsum("bji,bj->bi", W_use, g)

        _, Nx = x.shape
        div_terms = []
        for i in range(Nx):
            dFi_dx = torch.autograd.grad(
                F[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]
            div_terms.append(dFi_dx[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _weighted_trace_jacobian_ostp_from_autograd(dual, x, W):
    """
    Return the weighted-trace Jacobian in OSTP order as a (B,P) tensor.
    """
    S = _weighted_hessian_contraction_with_graph(dual, x, W)
    params = list(dual.parameters())
    rows = []
    for b in range(S.shape[0]):
        grads = torch.autograd.grad(S[b, 0], params, retain_graph=True, allow_unused=True)
        rows.append(tsop_to_ostp(_flatten_tsop(params, grads), dual.base_model))
    return torch.stack(rows, dim=0)


@pytest.mark.parametrize("W_mode", ["none", "3d", "4d"])
def test_dual_trace_weighted_value_matches_autograd(W_mode):
    torch.manual_seed(455)

    dual = _mk_models(Nx=2, O0=3, num_segments=3)
    x = torch.randn(3, 2)
    cache = _build_cache(dual, x)

    if W_mode == "none":
        W_ref = torch.eye(x.shape[1], dtype=x.dtype, device=x.device).expand(x.shape[0], x.shape[1], x.shape[1]).contiguous()
    elif W_mode == "3d":
        W_ref = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
        cache["W"] = W_ref.clone()
    elif W_mode == "4d":
        W_ref = torch.randn(x.shape[0], 1, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
        cache["W"] = W_ref.clone()
    else:
        raise ValueError(W_mode)

    S_ref = _weighted_hessian_contraction_with_graph(dual, x, W_ref)
    S_an = dual.grad_grad_trace_from_cache(cache, out_dim=None)

    assert S_an.shape == S_ref.shape == (x.shape[0], 1)
    assert torch.allclose(S_an, S_ref, atol=3e-8, rtol=0.0), (
        f"Weighted trace value mismatch (W_mode={W_mode}): "
        f"max|Δ|={float((S_an - S_ref).abs().max())}"
    )


@pytest.mark.parametrize("W_mode", ["none", "3d", "4d"])
def test_dual_trace_weighted_hessian_matches_autograd(W_mode):
    torch.manual_seed(456)

    # Keep P > CHUNK (64) so the chunked Hessian assembly path is exercised.
    dual = _mk_models(Nx=2, O0=4, num_segments=4)
    x = torch.randn(2, 2)
    cache = _build_cache(dual, x)

    seg_all = torch.arange(dual.stage0.base_model.num_segments, device=x.device, dtype=torch.long)
    dual.base_model.build_global_map_for_all_segments(seg_all, seg_all.numel())

    P = sum(p.numel() for p in dual.parameters())
    assert P > 64

    if W_mode == "none":
        W_ref = torch.eye(x.shape[1], dtype=x.dtype, device=x.device).expand(x.shape[0], x.shape[1], x.shape[1]).contiguous()
    elif W_mode == "3d":
        W_ref = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
        cache["W"] = W_ref.clone()
    elif W_mode == "4d":
        W_ref = torch.randn(x.shape[0], 1, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
        cache["W"] = W_ref.clone()
    else:
        raise ValueError(W_mode)

    J_ref = _weighted_trace_jacobian_ostp_from_autograd(dual, x, W_ref)
    H_ref = J_ref.t().matmul(J_ref)
    d_ref = (J_ref * J_ref).sum(dim=0)

    J_fast = dual._projected_trace_row_jacobian_from_cache(cache, out_dim=None)

    H_an = dual.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
    d_an = dual.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)

    assert torch.allclose(J_fast, J_ref, atol=1e-10, rtol=0.0), (
        f"Weighted trace row Jacobian mismatch (W_mode={W_mode}): "
        f"max|Δ|={float((J_fast - J_ref).abs().max())}"
    )
    assert torch.allclose(d_an, d_ref, atol=1e-10, rtol=0.0), (
        f"Weighted trace diag mismatch (W_mode={W_mode}): "
        f"max|Δ|={float((d_an - d_ref).abs().max())}"
    )
    assert torch.allclose(H_an, H_ref, atol=1e-10, rtol=0.0), (
        f"Weighted trace Hessian mismatch (W_mode={W_mode}): "
        f"max|Δ|={float((H_an - H_ref).abs().max())}"
    )
