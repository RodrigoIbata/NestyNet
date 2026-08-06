# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

SEED = 42
DTYPE = torch.float64
DEVICE = torch.device("cpu")
SEGMENTS = 3
BATCH_SIZE = 4
NX = 2
NOUT = 2
TOL = 1e-6


@pytest.fixture(scope="session", autouse=True)
def _seed_and_dtype():
    torch.manual_seed(SEED)
    torch.set_default_dtype(DTYPE)


@pytest.fixture(scope="function")
def model_and_data():
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_WN_Model",
        Nout_size=NOUT,
        Nx_size=NX,
        num_segments=SEGMENTS,
        model_scale=0.1,
        dtype=DTYPE,
        device=DEVICE,
    )
    bm = net.base_model
    x = torch.randn(BATCH_SIZE, NX, dtype=DTYPE, device=DEVICE, requires_grad=True)
    y = torch.randn(BATCH_SIZE, NOUT, dtype=DTYPE, device=DEVICE)
    segments = torch.tensor([0, 2], dtype=torch.long, device=DEVICE)
    return bm, x, y, segments


def _autograd_grad(outputs: torch.Tensor, inputs: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
    grads = []
    for o in range(outputs.shape[1]):
        g, = torch.autograd.grad(
            outputs[:, o].sum(),
            inputs,
            create_graph=create_graph,
            retain_graph=True,
        )
        grads.append(g)
    return torch.stack(grads, dim=1)  # [B, O, Nx]


def _autograd_hessian(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    G = _autograd_grad(outputs, inputs, create_graph=True)
    B, O, Nx = G.shape
    H = torch.empty(B, O, Nx, Nx, dtype=inputs.dtype, device=inputs.device)
    for o in range(O):
        for i in range(Nx):
            gi, = torch.autograd.grad(G[:, o, i].sum(), inputs, retain_graph=True, allow_unused=True)
            if gi is None:
                gi = torch.zeros_like(inputs)
            H[:, o, i] = gi
    return 0.5 * (H + H.transpose(-1, -2))


def _concat_param_grads(grads, bm):
    pieces = []
    for g, p in zip(grads, [bm.a_fit, bm.b_fit, bm.c_fit, bm.K_fit]):
        pieces.append(torch.zeros_like(p) if g is None else g)
    return torch.cat(pieces)


def _analytic_to_global_map(bm, segments: torch.Tensor) -> torch.Tensor:
    _, _, _, _, analytic_to_global_map, _ = bm.block_indices_for_segments(0, len(segments), segments.tolist())
    return analytic_to_global_map.to(device=DEVICE)


def test_basic_derivatives_grad_and_hessian(model_and_data):
    bm, x, _, _ = model_and_data

    out = bm(x)
    g_an = bm.grad(x)
    g_ag = _autograd_grad(out, x, create_graph=False)
    assert g_an.shape == g_ag.shape
    assert torch.allclose(g_an, g_ag, atol=TOL), f"grad max|Δ|={(g_an - g_ag).abs().max().item():.2e}"

    H_an = bm.grad_grad(x)
    H_ag = _autograd_hessian(out, x)
    assert H_an.shape == H_ag.shape
    assert torch.allclose(H_an, H_ag, atol=TOL), f"hessian max|Δ|={(H_an - H_ag).abs().max().item():.2e}"


def test_cached_jacobians_match_explicit_paths(model_and_data):
    bm, x, y, segments = model_and_data
    cache = bm.build_cache((x, y), segments)

    J = bm.analytic_jacobian_from_cache(cache)
    Je = bm.analytic_jacobian(x, segments)
    assert J.shape == Je.shape
    assert torch.allclose(Je, J, atol=1e-10)
    assert torch.allclose(bm.analytic_jacobian_from_cache_unedited(cache), J, atol=1e-10)

    GJ = bm.grad_analytic_jacobian_from_cache(cache)
    GJe = bm.grad_analytic_jacobian(x, segments)
    assert GJ.shape == GJe.shape
    assert torch.allclose(GJe, GJ, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_jacobian_from_cache(cache, out_dim=1), GJ[:, 1], atol=1e-10)


def test_grad_vjp_matches_autograd_parameter_gradient(model_and_data):
    bm, x, y, segments = model_and_data
    cache = bm.build_cache((x, y), segments)
    analytic_to_global_map = _analytic_to_global_map(bm, segments)
    P = cache["S"] * cache["Pseg"]

    for _ in range(3):
        w = torch.randn(BATCH_SIZE, NOUT, NX, dtype=DTYPE, device=DEVICE)
        scalar = (bm.grad(x) * w).sum()
        grads = torch.autograd.grad(
            scalar, [bm.a_fit, bm.b_fit, bm.c_fit, bm.K_fit],
            retain_graph=False, allow_unused=True,
        )
        g_global = _concat_param_grads(grads, bm)
        g_local = g_global[analytic_to_global_map].view(NOUT, P)
        g_an = bm.grad_analytic_vjp_from_cache(cache, w)
        assert torch.allclose(g_an, g_local, atol=1e-8)
        assert torch.allclose(bm.grad_analytic_vjp_from_cache_unedited(cache, w), g_an, atol=1e-12)

    for _ in range(3):
        o = 1
        w = torch.randn(BATCH_SIZE, NX, dtype=DTYPE, device=DEVICE)
        scalar = (bm.grad(x)[:, o] * w).sum()
        grads = torch.autograd.grad(
            scalar, [bm.a_fit, bm.b_fit, bm.c_fit, bm.K_fit],
            retain_graph=False, allow_unused=True,
        )
        g_global = _concat_param_grads(grads, bm)
        g_local = g_global[analytic_to_global_map].view(NOUT, P)[o:o+1]
        g_an = bm.grad_analytic_vjp_from_cache(cache, w, out_dim=o)
        assert torch.allclose(g_an, g_local, atol=1e-8)


def test_grad_cached_operator_family_matches_explicit_jacobian(model_and_data):
    bm, x, y, segments = model_and_data
    cache = bm.build_cache((x, y), segments)
    J = bm.grad_analytic_jacobian_from_cache(cache)  # [B, O, Nx, P]
    P = cache["S"] * cache["Pseg"]

    v = torch.randn(NOUT, P, dtype=DTYPE, device=DEVICE)
    w = torch.randn(BATCH_SIZE, NOUT, NX, dtype=DTYPE, device=DEVICE)

    jvp_ref = torch.einsum("bonp,op->bon", J, v)
    vjp_ref = torch.einsum("bonp,bon->op", J, w)
    H_ref = torch.einsum("boni,bonj->oij", J, J)
    D_ref = torch.einsum("bonp,bonp->op", J, J)

    assert torch.allclose(bm.grad_analytic_jvp_from_cache(cache, v), jvp_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_jvp_from_cache_unedited(cache, v), jvp_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_vjp_from_cache(cache, w), vjp_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_Hessian_from_cache(cache), H_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_Hessian_from_cache_unedited(cache), H_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_Hessian_diag_from_cache(cache), D_ref, atol=1e-10)

    o = 1
    J_one = bm.grad_analytic_jacobian_from_cache(cache, out_dim=o)
    v_one = torch.randn(P, dtype=DTYPE, device=DEVICE)
    w_one = torch.randn(BATCH_SIZE, NX, dtype=DTYPE, device=DEVICE)

    jvp_one_ref = torch.einsum("bnp,p->bn", J_one, v_one)
    vjp_one_ref = torch.einsum("bnp,bn->p", J_one, w_one).unsqueeze(0)
    H_one_ref = torch.einsum("bni,bnj->ij", J_one, J_one).unsqueeze(0)
    D_one_ref = torch.einsum("bnp,bnp->p", J_one, J_one).unsqueeze(0)

    assert torch.allclose(bm.grad_analytic_jvp_from_cache(cache, v_one, out_dim=o), jvp_one_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_vjp_from_cache(cache, w_one, out_dim=o), vjp_one_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_Hessian_from_cache(cache, out_dim=o), H_one_ref, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_Hessian_diag_from_cache(cache, out_dim=o), D_one_ref, atol=1e-10)

    cache_w = dict(cache)
    sw = torch.rand(BATCH_SIZE, dtype=DTYPE, device=DEVICE)
    cache_w["sample_weights"] = sw
    w_eff = sw[:, None, None].expand(BATCH_SIZE, NOUT, NX)

    H_ref_w = torch.einsum("bon,boni,bonj->oij", w_eff, J, J)
    D_ref_w = torch.einsum("bon,bonp->op", w_eff, J.square())

    assert torch.allclose(bm.grad_analytic_Hessian_from_cache(cache_w), H_ref_w, atol=1e-10)
    assert torch.allclose(bm.grad_analytic_Hessian_diag_from_cache(cache_w), D_ref_w, atol=1e-10)
