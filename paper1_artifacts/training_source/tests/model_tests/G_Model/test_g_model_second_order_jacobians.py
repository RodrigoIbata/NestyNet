# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)


def _make_model():
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=2,
        Nx_size=3,
        num_segments=6,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    return net.base_model


def _make_cache():
    torch.manual_seed(2026)
    bm = _make_model()
    x = torch.randn(4, 3, dtype=torch.float64)
    y = torch.randn(4, 2, dtype=torch.float64)
    cache = bm.build_cache((x, y), segments=torch.arange(4))
    return bm, cache


def _second_order_gram(J, sample_weights=None):
    if J.dim() == 5:
        B, O, Nx, Ny, P = J.shape
        J_flat = J.view(B, O, Nx * Ny, P)
        if sample_weights is None:
            H = torch.einsum("bokp,bokq->opq", J_flat, J_flat)
            d = torch.einsum("bokp,bokp->op", J_flat, J_flat)
            return H, d

        w = torch.as_tensor(sample_weights, device=J.device, dtype=J.dtype).view(B, O, Nx * Ny)
        H = torch.einsum("bok,bokp,bokq->opq", w, J_flat, J_flat)
        d = torch.einsum("bok,bokp,bokp->op", w, J_flat, J_flat)
        return H, d

    if J.dim() == 4:
        B, Nx, Ny, P = J.shape
        J_flat = J.view(B, Nx * Ny, P)
        if sample_weights is None:
            H = torch.einsum("bkp,bkq->pq", J_flat, J_flat)
            d = torch.einsum("bkp,bkp->p", J_flat, J_flat)
            return H.unsqueeze(0), d.unsqueeze(0)

        w = torch.as_tensor(sample_weights, device=J.device, dtype=J.dtype).view(B, Nx * Ny)
        H = torch.einsum("bk,bkp,bkq->pq", w, J_flat, J_flat)
        d = torch.einsum("bk,bkp,bkp->p", w, J_flat, J_flat)
        return H.unsqueeze(0), d.unsqueeze(0)

    raise RuntimeError(f"Unexpected second-order Jacobian shape {tuple(J.shape)}")


def _trace_gram(J, sample_weights=None):
    if J.dim() == 3:
        if sample_weights is None:
            H = torch.einsum("bop,boq->opq", J, J)
            d = torch.einsum("bop,bop->op", J, J)
            return H, d

        w = torch.as_tensor(sample_weights, device=J.device, dtype=J.dtype)
        H = torch.einsum("bo,bop,boq->opq", w, J, J)
        d = torch.einsum("bo,bop,bop->op", w, J, J)
        return H, d

    if J.dim() == 2:
        if sample_weights is None:
            H = torch.einsum("bp,bq->pq", J, J)
            d = torch.einsum("bp,bp->p", J, J)
            return H.unsqueeze(0), d.unsqueeze(0)

        w = torch.as_tensor(sample_weights, device=J.device, dtype=J.dtype)
        H = torch.einsum("b,bp,bq->pq", w, J, J)
        d = torch.einsum("b,bp,bp->p", w, J, J)
        return H.unsqueeze(0), d.unsqueeze(0)

    raise RuntimeError(f"Unexpected trace Jacobian shape {tuple(J.shape)}")


@pytest.mark.parametrize("out_dim", [None, 1])
@pytest.mark.parametrize("use_weights", [False, True])
def test_grad_grad_jacobian_reconstructs_existing_hessian(out_dim, use_weights):
    bm, cache = _make_cache()

    sample_weights = None
    if use_weights:
        B = cache["x"].shape[0]
        O = cache["O"]
        Nx = cache["x"].shape[1]
        sample_weights = torch.rand(B, O, Nx, Nx, dtype=cache["x"].dtype, device=cache["x"].device)
        cache["sample_weights"] = sample_weights

    J = bm.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
    H = bm.grad_grad_analytic_Hessian_from_cache(cache, out_dim=out_dim)
    d = bm.grad_grad_analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

    w_use = None if sample_weights is None else sample_weights[:, int(out_dim)] if out_dim is not None else sample_weights
    H_ref, d_ref = _second_order_gram(J, sample_weights=w_use)

    assert torch.allclose(H, H_ref, atol=1e-12, rtol=0.0), (
        f"grad_grad Jacobian/Hessian mismatch (out_dim={out_dim}, use_weights={use_weights}): "
        f"max|Δ|={float((H - H_ref).abs().max())}"
    )
    assert torch.allclose(d, d_ref, atol=1e-12, rtol=0.0), (
        f"grad_grad Jacobian/Hdiag mismatch (out_dim={out_dim}, use_weights={use_weights}): "
        f"max|Δ|={float((d - d_ref).abs().max())}"
    )


@pytest.mark.parametrize("out_dim", [None, 1])
@pytest.mark.parametrize("use_weights", [False, True])
def test_grad_grad_trace_jacobian_reconstructs_existing_hessian(out_dim, use_weights):
    bm, cache = _make_cache()

    sample_weights = None
    if use_weights:
        B = cache["x"].shape[0]
        O = cache["O"]
        sample_weights = torch.rand(B, O, dtype=cache["x"].dtype, device=cache["x"].device)
        cache["sample_weights"] = sample_weights

    J = bm.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim)
    H = bm.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=out_dim)
    d = bm.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

    w_use = None if sample_weights is None else sample_weights[:, int(out_dim)] if out_dim is not None else sample_weights
    H_ref, d_ref = _trace_gram(J, sample_weights=w_use)

    assert torch.allclose(H, H_ref, atol=1e-12, rtol=0.0), (
        f"trace Jacobian/Hessian mismatch (out_dim={out_dim}, use_weights={use_weights}): "
        f"max|Δ|={float((H - H_ref).abs().max())}"
    )
    assert torch.allclose(d, d_ref, atol=1e-12, rtol=0.0), (
        f"trace Jacobian/Hdiag mismatch (out_dim={out_dim}, use_weights={use_weights}): "
        f"max|Δ|={float((d - d_ref).abs().max())}"
    )
