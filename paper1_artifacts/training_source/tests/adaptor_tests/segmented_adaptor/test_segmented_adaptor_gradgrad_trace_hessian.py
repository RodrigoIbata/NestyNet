# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _mk_segmented(Nx=2, O=3, num_segments=9, device="cpu"):
    kw = dict(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device=device,
        num_segments=num_segments,
    )
    model = nestynet.nets.NestyNet_Model(Nout_size=O, Nx_size=Nx, **kw)
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _build_cache(segmented, x):
    y = torch.zeros(x.shape[0], segmented.base_model.Nout_size, dtype=x.dtype, device=x.device)
    return segmented.build_cache((x, y))


def _flatten_tsop(params, grads):
    rows = []
    for p, g in zip(params, grads):
        rows.append((torch.zeros_like(p) if g is None else g).reshape(-1))
    return torch.cat(rows, dim=0)


def _laplacian_with_graph(segmented, x, out_dim):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = segmented(x_req)[:, out_dim : out_dim + 1]
        g = torch.autograd.grad(
            f.sum(), x_req, create_graph=True, retain_graph=True
        )[0]

        div_terms = []
        for i in range(x.shape[1]):
            dgi_dx = torch.autograd.grad(
                g[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]
            div_terms.append(dgi_dx[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _projected_trace_with_graph(segmented, x, Q, out_dim):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = segmented(x_req)[:, out_dim : out_dim + 1]
        g = torch.autograd.grad(
            f.sum(), x_req, create_graph=True, retain_graph=True
        )[0]

        Q_use = Q.squeeze(1) if Q.dim() == 4 else Q
        F = torch.einsum("bji,bj->bi", Q_use, g)

        div_terms = []
        for i in range(x.shape[1]):
            dFi_dx = torch.autograd.grad(
                F[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]
            div_terms.append(dFi_dx[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _laplacian_jacobian_ostp_from_autograd(segmented, x, out_dim, P_out):
    S = _laplacian_with_graph(segmented, x, out_dim)
    params = list(segmented.base_model.parameters())
    rows = []
    start = out_dim * P_out
    stop = start + P_out

    for b in range(S.shape[0]):
        grads = torch.autograd.grad(
            S[b, 0], params, retain_graph=True, allow_unused=True
        )
        g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), segmented.base_model)
        rows.append(g_ostp[start:stop])

    return torch.stack(rows, dim=0)


def _projected_trace_jacobian_ostp_from_autograd(segmented, x, Q, out_dim, P_out):
    S = _projected_trace_with_graph(segmented, x, Q, out_dim)
    params = list(segmented.base_model.parameters())
    rows = []
    start = out_dim * P_out
    stop = start + P_out

    for b in range(S.shape[0]):
        grads = torch.autograd.grad(
            S[b, 0], params, retain_graph=True, allow_unused=True
        )
        g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), segmented.base_model)
        rows.append(g_ostp[start:stop])

    return torch.stack(rows, dim=0)


@pytest.mark.parametrize("weight_mode", ["none", "by_output"])
def test_segmented_trace_hessian_matches_autograd(weight_mode):
    torch.manual_seed(789)

    segmented = _mk_segmented(Nx=2, O=3, num_segments=9)
    x = torch.randn(2, 2)
    cache = _build_cache(segmented, x)

    H_all = segmented.base_model.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
    d_all = segmented.base_model.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)

    P_out = H_all.shape[-1]
    assert P_out > 64

    if weight_mode == "none":
        sample_weights = None
    elif weight_mode == "by_output":
        sample_weights = torch.rand(x.shape[0], segmented.base_model.Nout_size, dtype=x.dtype, device=x.device)
        cache["sample_weights"] = sample_weights
        H_all = segmented.base_model.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
        d_all = segmented.base_model.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)
    else:
        raise ValueError(weight_mode)

    for out_dim in range(segmented.base_model.Nout_size):
        J_ref = _laplacian_jacobian_ostp_from_autograd(segmented, x, out_dim, P_out)

        if sample_weights is None:
            H_ref = J_ref.t().matmul(J_ref)
            d_ref = (J_ref * J_ref).sum(dim=0)
        else:
            w = sample_weights[:, out_dim]
            H_ref = torch.einsum("b,bi,bj->ij", w, J_ref, J_ref)
            d_ref = torch.einsum("b,bi->i", w, J_ref * J_ref)

        H_an = H_all[out_dim]
        d_an = d_all[out_dim]

        assert torch.allclose(d_an, d_ref, atol=1e-10, rtol=0.0), (
            f"Segmented trace diag mismatch (weight_mode={weight_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((d_an - d_ref).abs().max())}"
        )
        assert torch.allclose(H_an, H_ref, atol=1e-10, rtol=0.0), (
            f"Segmented trace Hessian mismatch (weight_mode={weight_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((H_an - H_ref).abs().max())}"
        )

    H_one = segmented.base_model.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=1).squeeze(0)
    d_one = segmented.base_model.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=1).squeeze(0)
    J_one = _laplacian_jacobian_ostp_from_autograd(segmented, x, out_dim=1, P_out=P_out)

    if sample_weights is None:
        H_ref_one = J_one.t().matmul(J_one)
        d_ref_one = (J_one * J_one).sum(dim=0)
    else:
        w_one = sample_weights[:, 1]
        H_ref_one = torch.einsum("b,bi,bj->ij", w_one, J_one, J_one)
        d_ref_one = torch.einsum("b,bi->i", w_one, J_one * J_one)

    assert torch.allclose(d_one, d_ref_one, atol=1e-10, rtol=0.0), (
        f"Segmented trace diag mismatch (weight_mode={weight_mode}, out_dim=1): "
        f"max|Δ|={float((d_one - d_ref_one).abs().max())}"
    )
    assert torch.allclose(H_one, H_ref_one, atol=1e-10, rtol=0.0), (
        f"Segmented trace Hessian mismatch (weight_mode={weight_mode}, out_dim=1): "
        f"max|Δ|={float((H_one - H_ref_one).abs().max())}"
    )


@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_segmented_projected_trace_matches_autograd(projection_mode):
    torch.manual_seed(790)

    segmented = _mk_segmented(Nx=2, O=3, num_segments=9)
    x = torch.randn(2, 2)
    cache = _build_cache(segmented, x)

    P_out = int(cache["S"] * cache["Pseg"])
    assert P_out > 64

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    elif projection_mode == "4d":
        Q = torch.randn(x.shape[0], 1, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        raise ValueError(projection_mode)

    cache["trace_projection"] = Q.clone()

    H_all = segmented.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
    d_all = segmented.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)

    for out_dim in range(segmented.base_model.Nout_size):
        S_ref = _projected_trace_with_graph(segmented, x, Q, out_dim).reshape(-1)
        J_ref = _projected_trace_jacobian_ostp_from_autograd(segmented, x, Q, out_dim, P_out)
        H_ref = J_ref.t().matmul(J_ref)
        d_ref = (J_ref * J_ref).sum(dim=0)

        v = torch.randn(P_out, dtype=x.dtype, device=x.device)
        w = torch.randn(x.shape[0], dtype=x.dtype, device=x.device)

        val_an = segmented.grad_grad_trace_from_cache(cache, out_dim=out_dim).reshape(-1)
        jvp_an = segmented.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=out_dim).reshape(-1)
        vjp_an = segmented.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim=out_dim).reshape(-1)

        assert torch.allclose(val_an, S_ref, atol=1e-10, rtol=0.0), (
            f"Segmented projected trace mismatch (projection_mode={projection_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((val_an - S_ref).abs().max())}"
        )
        assert torch.allclose(jvp_an, J_ref.matmul(v), atol=1e-10, rtol=0.0), (
            f"Segmented projected-trace JVP mismatch (projection_mode={projection_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((jvp_an - J_ref.matmul(v)).abs().max())}"
        )
        assert torch.allclose(vjp_an, J_ref.t().matmul(w), atol=1e-10, rtol=0.0), (
            f"Segmented projected-trace VJP mismatch (projection_mode={projection_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((vjp_an - J_ref.t().matmul(w)).abs().max())}"
        )
        assert torch.allclose(d_all[out_dim], d_ref, atol=1e-10, rtol=0.0), (
            f"Segmented projected-trace diag mismatch (projection_mode={projection_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((d_all[out_dim] - d_ref).abs().max())}"
        )
        assert torch.allclose(H_all[out_dim], H_ref, atol=1e-10, rtol=0.0), (
            f"Segmented projected-trace Hessian mismatch (projection_mode={projection_mode}, out_dim={out_dim}): "
            f"max|Δ|={float((H_all[out_dim] - H_ref).abs().max())}"
        )

    H_one = segmented.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=1).squeeze(0)
    d_one = segmented.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=1).squeeze(0)
    J_one = _projected_trace_jacobian_ostp_from_autograd(segmented, x, Q, out_dim=1, P_out=P_out)

    assert torch.allclose(d_one, (J_one * J_one).sum(dim=0), atol=1e-10, rtol=0.0), (
        f"Segmented projected-trace diag mismatch (projection_mode={projection_mode}, out_dim=1): "
        f"max|Δ|={float((d_one - (J_one * J_one).sum(dim=0)).abs().max())}"
    )
    assert torch.allclose(H_one, J_one.t().matmul(J_one), atol=1e-10, rtol=0.0), (
        f"Segmented projected-trace Hessian mismatch (projection_mode={projection_mode}, out_dim=1): "
        f"max|Δ|={float((H_one - J_one.t().matmul(J_one)).abs().max())}"
    )
