# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_dual_segmented_adaptor_trace.py
#
# Validation for DualSegmentedAdaptor.grad_grad_trace_from_cache():
#   (A) Forward check: closed-form Laplacian equals autograd Laplacian
#   (B) Adjoint check: <A, tr(H)>_x differentiated w.r.t θ matches analytic VJP
#
import pytest
import torch

import nestynet
from nestynet.adaptors.param_order import ostp_to_tsop

torch.set_default_dtype(torch.float64)

# --- helpers -----------------------------------------------------------------

def _mk_models(Nx, O0, num_segments, device="cpu"):
    """
    Build a two-stage segmented stack and the flattened DualSegmentedAdaptor:
        stage0: (Nx -> O0)
        stage1: (O0 -> 1)
        dual  : stage0 | stage1 (stage-major OSTP externally, TSOP internally)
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
    """DualSegmentedAdaptor.build_cache expects (x, y); y is unused here, pass zeros."""
    y = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
    return dual.build_cache((x, y))

def _laplacian_autograd_forward_only(dual, x):
    """
    Vectorized per-sample Laplacian via autograd for *forward* comparison:
      Δf_b = sum_i ∂² f_b / ∂x_{b,i}²
    This version does NOT keep a graph (used for the forward equality test).
    Returns: (B,1)
    """
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)        # (B,Nx)
        f = dual(x_req)                                # (B,1)
        g = torch.autograd.grad(f.sum(), x_req, create_graph=True)[0]  # (B,Nx)
        B, Nx = x.shape
        diag_terms = []
        for i in range(Nx):
            Hi = torch.autograd.grad(g[:, i].sum(), x_req, retain_graph=(i < Nx-1))[0]  # (B,Nx)
            diag_terms.append(Hi[:, i])
        lap = torch.stack(diag_terms, dim=-1).sum(-1, keepdim=True)  # (B,1)
        return lap.detach()  # forward-only comparison, no graph needed

def _laplacian_autograd_with_graph(dual, x):
    """
    Graph-carrying Laplacian for the adjoint test.
    We keep the graph alive during the inner grads so we can backprop once more
    through s = <A, Δf>.
    """
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = dual(x_req)  # (B,1)

        # 1st derivative wrt x — keep the graph
        g = torch.autograd.grad(
            f.sum(), x_req, create_graph=True, retain_graph=True
        )[0]  # (B,Nx)

        B, Nx = x.shape
        diag_terms = []
        for i in range(Nx):
            # 2nd derivative wrt x — also keep the graph
            Hi = torch.autograd.grad(
                g[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]  # (B,Nx)
            diag_terms.append(Hi[:, i])  # (B,)

        lap = torch.stack(diag_terms, dim=-1).sum(-1, keepdim=True)  # (B,1)
        return lap  # still requires grad w.r.t. parameters

def _flatten_tsop(ps, grads):
    # Flatten grads in the exact iteration order of parameters (module TSOP)
    rows = []
    for p, g in zip(ps, grads):
        rows.append((torch.zeros_like(p) if g is None else g).reshape(-1))
    return torch.cat(rows, dim=0)  # (Nθ,)

# --- tests -------------------------------------------------------------------

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])     # stage-0 outputs (Nmid)
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_dual_trace_matches_autograd(num_segments, O0, Nx, B):
    """
    (A) Forward check: grad_grad_trace_from_cache equals Laplacian from autograd.
    """
    torch.manual_seed(0)
    _, _, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Analytic Laplacian (B,1)
    t_an = dual.grad_grad_trace_from_cache(cache)                   # (B,1)

    # Reference Laplacian via autograd (B,1), forward-only graph
    t_ref = _laplacian_autograd_forward_only(dual, x)

    diff = (t_an - t_ref)
    tol = 1e-8 * (1.0 + float(t_ref.norm()))
    assert diff.norm() <= tol, \
        f"Laplacian mismatch: ||analytic - autograd||={float(diff.norm())}, ||ref||={float(t_ref.norm())}"

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
def test_dual_trace_vjp_matches_autograd(num_segments, O0, Nx, B):
    """
    (B) Adjoint check: For random weights A (B,1),
        s(θ) = <A, tr(∇²_x f(x;θ))>
    the parameter gradient ∇_θ s computed by autograd matches
    grad_grad_trace_analytic_vjp_from_cache(cache, A).

    IMPORTANT: The analytic VJP returns gradients in **stage-major OSTP**:
       [ stage0(OSTP) | stage1(OSTP) ].
    Autograd produces TSOP (module iteration order).  Convert analytic → TSOP
    per stage before comparing.
    """
    torch.manual_seed(1)
    s0, s1, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Random weights (B,1)
    A = torch.randn(x.shape[0], 1, dtype=x.dtype, device=x.device)

    # Analytic VJP: row (1, P0+P1) in stage-major OSTP
    g_an_ostp = dual.grad_grad_trace_analytic_vjp_from_cache(cache, A, out_dim=None).reshape(-1)

    # Convert analytic to TSOP, per stage, then concatenate (stage0 TSOP | stage1 TSOP)
    P0 = dual.P0
    g0_tsop = ostp_to_tsop(g_an_ostp[:P0].contiguous(), s0.base_model)
    g1_tsop = ostp_to_tsop(g_an_ostp[P0:].contiguous(), s1.base_model)
    g_an_tsop = torch.cat([g0_tsop, g1_tsop], dim=0)

    # Autograd reference: s = <A, Δf> with a graph-carrying Laplacian
    lap_graph = _laplacian_autograd_with_graph(dual, x)   # (B,1), requires grad w.r.t params
    s = (A * lap_graph).sum()

    ps = list(dual.parameters())               # TSOP order
    g_ref = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref_flat = _flatten_tsop(ps, g_ref)

    # Tight float64 equality
    assert torch.allclose(g_an_tsop, g_ref_flat, atol=1e-10, rtol=0.0), \
        f"Trace VJP mismatch: max|Δ|={float((g_an_tsop - g_ref_flat).abs().max())}"
