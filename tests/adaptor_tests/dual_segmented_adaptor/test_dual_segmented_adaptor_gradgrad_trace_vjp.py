# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#
# Validation for DualSegmentedAdaptor.grad_grad_trace_analytic_vjp_from_cache():
#   s(θ) = sum_b w_b * <W_b, ∇²_x f_b(x;θ)>
# and its gradient wrt parameters in **OSTP** order (matching module .parameters()).
#
# We cover:
#   - No W in cache  → identity (Laplacian) weighting
#   - W in cache as (B,Nx,Nx)
#   - W in cache as (B,1,Nx,Nx)
#   - w provided as (B,) or (B,1)
#
import pytest
import torch

import nestynet
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)

# ---------- helpers ----------

def _mk_models(Nx, O0, num_segments, device="cpu"):
    """
    stage0: (Nx -> O0)
    stage1: (O0 -> 1)
    dual  : stage0 | stage1 (flattened)
    """
    from nestynet.adaptors.adaptors import SegmentedAdaptor
    from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor

    kw = dict(model_base_name="G_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=num_segments)

    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=1,  Nx_size=O0, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(m1.base_model.num_segments))
    dual = DualSegmentedAdaptor(s0, s1)
    return s0, s1, dual

def _build_cache(dual, x):
    """DualSegmentedAdaptor.build_cache expects (x, y); y is unused here."""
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

    Identity used: <W, H> = sum_i ∂/∂x_i [ <col_i(W), g> ],
    where g = ∇_x f and col_i(W) is the i-th column of W. Implemented as:
    F = Wᵀ @ g  (column-wise), then divergence_x(F).
    """
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)       # (B,Nx)
        f = dual(x_req)                                # (B,1)
        g = torch.autograd.grad(
            f.sum(), x_req, create_graph=True, retain_graph=True
        )[0]                                          # (B,Nx)

        # F_i = <W_i, g>  → F = W g   (B,Nx)
        # W accepted as (B,Nx,Nx) or (B,1,Nx,Nx); reduce to (B,Nx,Nx) for einsum
        if W.dim() == 4:
            W_use = W.squeeze(1)                      # (B,Nx,Nx)
        else:
            W_use = W                                 # (B,Nx,Nx)

        F = torch.einsum('bji,bj->bi', W_use, g)      # (B,Nx) uses Wᵀ

        # Divergence: sum_i ∂F_i/∂x_i
        B, Nx = x.shape
        div_terms = []
        for i in range(Nx):
            dFi_dx = torch.autograd.grad(
                F[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]                                      # (B,Nx)
            div_terms.append(dFi_dx[:, i])            # (B,)

        S = torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)  # (B,1)
        return S  # requires grad wrt parameters

# ---------- tests ----------

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("w_dim", [1, 2])     # 1 → (B,), 2 → (B,1)
@pytest.mark.parametrize("W_mode", ["none", "3d", "4d"])  # no W, (B,Nx,Nx), (B,1,Nx,Nx)
def test_dual_trace_weighted_vjp_matches_autograd(num_segments, O0, Nx, B, w_dim, W_mode):
    torch.manual_seed(123)
    _, _, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Ensure composite order-mapping is available for TSOP <-> OSTP conversions
    seg_all = torch.arange(dual.stage0.base_model.num_segments, device=x.device, dtype=torch.long)
    dual.base_model.build_global_map_for_all_segments(seg_all, seg_all.numel())

    # ----- weights w -----
    w = torch.randn(B, 1, dtype=x.dtype, device=x.device)
    if w_dim == 1:
        w_in = w.view(B)
    else:
        w_in = w.clone()

    # ----- projection W (optional) -----
    if W_mode == "none":
        W = torch.eye(Nx, dtype=x.dtype, device=x.device).expand(B, Nx, Nx).contiguous()
        # do NOT put W into cache → method should default to identity
    elif W_mode == "3d":
        W = torch.randn(B, Nx, Nx, dtype=x.dtype, device=x.device)
        cache["W"] = W.clone()                # (B,Nx,Nx)
    elif W_mode == "4d":
        W = torch.randn(B, 1, Nx, Nx, dtype=x.dtype, device=x.device)
        cache["W"] = W.clone()                # (B,1,Nx,Nx)
    else:
        raise ValueError(W_mode)

    # ----- analytic VJP (OSTP order expected) -----
    g_an = dual.grad_grad_trace_analytic_vjp_from_cache(cache, w_in, out_dim=None).reshape(-1)

    # ----- autograd reference -----
    # Build S = <W, Hessian> sample-wise with graph, then s = sum_b w_b * S_b
    if W_mode == "none":
        # Use identity for the reference path as well
        W_ref = torch.eye(Nx, dtype=x.dtype, device=x.device).expand(B, Nx, Nx).contiguous()
    else:
        W_ref = cache["W"]

    S = _weighted_hessian_contraction_with_graph(dual, x, W_ref)   # (B,1)
    s = (w * S).sum()                                              # scalar

    ps = list(dual.parameters())                                   # TSOP order
    g_ref = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref_flat = _flatten_tsop(ps, g_ref)

    # Map autograd TSOP -> OSTP to compare against analytic OSTP
    g_ref_ostp = tsop_to_ostp(g_ref_flat, dual.base_model)

    # ----- compare (float64-tight) -----
    assert torch.allclose(g_an, g_ref_ostp, atol=1e-10, rtol=0.0), \
        f"Weighted trace VJP mismatch (W_mode={W_mode}, w_dim={w_dim}): " \
        f"max|Δ|={float((g_an - g_ref_ostp).abs().max())}"

