# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.nets import G_Model, G_Model_ZeroAtOrigin


def _make_models():
    dtype = torch.float64
    device = torch.device("cpu")
    kwargs = dict(
        Nout_size=2,
        Nx_size=3,
        num_segments=4,
        model_scale=0.1,
        dtype=dtype,
        device=device,
    )
    torch.manual_seed(1234)
    anchored = G_Model_ZeroAtOrigin(**kwargs)
    baseline = G_Model(**kwargs)
    baseline.load_state_dict(anchored.state_dict())
    return anchored, baseline


def test_forward_is_zero_at_origin():
    model, _ = _make_models()
    x0 = torch.zeros(7, model.Nx_size, dtype=model.dtype, device=model.device)
    y0 = model(x0)
    assert torch.allclose(y0, torch.zeros_like(y0), atol=1e-14, rtol=0.0)


def test_jacobian_matches_base_minus_origin():
    anchored, baseline = _make_models()
    B = 5
    x = torch.randn(B, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device)
    y = torch.zeros(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    seg = torch.arange(anchored.num_segments, device=anchored.device)

    cache = anchored.build_cache((x, y), seg)
    J = anchored.analytic_jacobian_from_cache(cache)  # [B, O, P]

    J_base_x = baseline.analytic_jacobian(x, seg)
    J_base_0 = baseline.analytic_jacobian(
        torch.zeros(1, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device),
        seg,
    )
    J_ref = J_base_x - J_base_0.expand(B, -1, -1)
    assert torch.allclose(J, J_ref, atol=1e-12, rtol=1e-10)


def test_hessian_and_diag_match_jacobian_products():
    anchored, _ = _make_models()
    B = 6
    x = torch.randn(B, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device)
    y = torch.zeros(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    seg = torch.arange(anchored.num_segments, device=anchored.device)
    cache = anchored.build_cache((x, y), seg)

    J = anchored.analytic_jacobian_from_cache(cache)  # [B, O, P]
    H = anchored.analytic_Hessian_from_cache(cache)   # [O, P, P]
    D = anchored.analytic_Hessian_diag_from_cache(cache)  # [O, P]

    H_ref = torch.einsum("bop,boq->opq", J, J)
    D_ref = torch.einsum("bop,bop->op", J, J)

    assert torch.allclose(H, H_ref, atol=1e-12, rtol=1e-10)
    assert torch.allclose(D, D_ref, atol=1e-12, rtol=1e-10)

    J1 = anchored.analytic_jacobian_from_cache(cache, out_dim=1)      # [B, P]
    H1 = anchored.analytic_Hessian_from_cache(cache, out_dim=1)[0]    # [P, P]
    D1 = anchored.analytic_Hessian_diag_from_cache(cache, out_dim=1)[0]  # [P]
    H1_ref = torch.einsum("bp,bq->pq", J1, J1)
    D1_ref = torch.einsum("bp,bp->p", J1, J1)

    assert torch.allclose(H1, H1_ref, atol=1e-12, rtol=1e-10)
    assert torch.allclose(D1, D1_ref, atol=1e-12, rtol=1e-10)


def test_loss_only_cache_skips_derivative_tensors():
    anchored, _ = _make_models()
    B = 7
    x = torch.randn(B, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device)
    y = torch.zeros(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    seg = torch.arange(anchored.num_segments, device=anchored.device)

    full = anchored.build_cache((x, y), seg)
    lite = anchored.build_cache((x, y), seg, need_derivatives=False)

    assert "sigma" in full
    assert "sigma" not in lite
    assert "sigma" not in lite["_zero_cache_loss_only"]
    assert torch.equal(full["f"], lite["f"])
    assert torch.equal(full["f0"], lite["f0"])
    assert torch.equal(full["soft"], lite["soft"])


def test_matfree_fast_paths_match_anchored_jacobian_products():
    anchored, _ = _make_models()
    B = 8
    R = 4
    x = torch.randn(B, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device)
    y = torch.zeros(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    seg = torch.arange(anchored.num_segments, device=anchored.device)
    cache = anchored.build_cache((x, y), seg)
    J_all = anchored.analytic_jacobian_from_cache(cache)
    P = cache["S"] * cache["Pseg"]

    row_weight = torch.linspace(
        0.25, 1.75, B * anchored.Nout_size,
        dtype=anchored.dtype,
        device=anchored.device,
    ).reshape(B, anchored.Nout_size)

    V_all = torch.randn(anchored.Nout_size, P, dtype=anchored.dtype, device=anchored.device)
    Jv_all = anchored.analytic_jvp_from_cache(cache, V_all, out_dim=None)
    Jv_all_ref = torch.einsum("bop,op->bo", J_all, V_all)
    assert torch.allclose(Jv_all, Jv_all_ref, atol=1e-12, rtol=1e-10)

    W_all = torch.randn(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    JTw_all = anchored.analytic_vjp_from_cache(cache, W_all, out_dim=None)
    JTw_all_ref = torch.einsum("bo,bop->op", W_all, J_all)
    assert torch.allclose(JTw_all, JTw_all_ref, atol=1e-12, rtol=1e-10)

    for out_dim in range(anchored.Nout_size):
        J = J_all[:, out_dim]
        V_rows = torch.randn(R, P, dtype=anchored.dtype, device=anchored.device)
        W_cols = torch.randn(B, R, dtype=anchored.dtype, device=anchored.device)

        JV = anchored.analytic_jvp_multi_from_cache(cache, V_rows, out_dim=out_dim)
        JV_ref = J @ V_rows.t()
        assert torch.allclose(JV, JV_ref, atol=1e-12, rtol=1e-10)

        JTW = anchored.analytic_vjp_multi_from_cache(cache, W_cols, out_dim=out_dim)
        JTW_ref = W_cols.t() @ J
        assert torch.allclose(JTW, JTW_ref, atol=1e-12, rtol=1e-10)

        v = torch.randn(P, dtype=anchored.dtype, device=anchored.device)
        got_vec = anchored.normal_matvec_from_cache(cache, v, out_dim=out_dim, row_weight=row_weight)
        ref_vec = J.t() @ (row_weight[:, out_dim] * (J @ v))
        assert torch.allclose(got_vec, ref_vec, atol=1e-12, rtol=1e-10)

        V_mat = torch.randn(P, R, dtype=anchored.dtype, device=anchored.device)
        got_mat = anchored.normal_matmat_from_cache(cache, V_mat, out_dim=out_dim, row_weight_scalar=1.3)
        ref_mat = J.t() @ (1.3 * (J @ V_mat))
        assert torch.allclose(got_mat, ref_mat, atol=1e-12, rtol=1e-10)


def test_single_output_matfree_paths_accept_implicit_out_dim():
    dtype = torch.float64
    device = torch.device("cpu")
    torch.manual_seed(4321)
    anchored = G_Model_ZeroAtOrigin(
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.1,
        dtype=dtype,
        device=device,
    )
    B = 6
    R = 3
    x = torch.randn(B, anchored.Nx_size, dtype=dtype, device=device)
    y = torch.zeros(B, anchored.Nout_size, dtype=dtype, device=device)
    seg = torch.arange(anchored.num_segments, device=device)
    cache = anchored.build_cache((x, y), seg)
    J = anchored.analytic_jacobian_from_cache(cache, out_dim=0)
    P = cache["S"] * cache["Pseg"]

    V_rows = torch.randn(R, P, dtype=dtype, device=device)
    JV = anchored.analytic_jvp_multi_from_cache(cache, V_rows, out_dim=None)
    assert torch.allclose(JV, J @ V_rows.t(), atol=1e-12, rtol=1e-10)

    W_cols = torch.randn(B, R, dtype=dtype, device=device)
    JTW = anchored.analytic_vjp_multi_from_cache(cache, W_cols, out_dim=None)
    assert torch.allclose(JTW, W_cols.t() @ J, atol=1e-12, rtol=1e-10)

    V_mat = torch.randn(P, R, dtype=dtype, device=device)
    got = anchored.normal_matmat_from_cache(cache, V_mat, out_dim=None)
    ref = J.t() @ (J @ V_mat)
    assert torch.allclose(got, ref, atol=1e-12, rtol=1e-10)


def test_analytic_normal_equations_match_anchored_jacobian_products():
    anchored, _ = _make_models()
    B = 5
    x = torch.randn(B, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device)
    y = torch.zeros(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    seg = torch.arange(anchored.num_segments, device=anchored.device)
    cache = anchored.build_cache((x, y), seg)
    J = anchored.analytic_jacobian_from_cache(cache)
    rhs = torch.randn(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)

    JTrhs, H, D = anchored.analytic_normal_equations_from_cache(cache, rhs)
    assert torch.allclose(JTrhs, torch.einsum("bo,bop->op", rhs, J), atol=1e-12, rtol=1e-10)
    assert torch.allclose(H, torch.einsum("bop,boq->opq", J, J), atol=1e-12, rtol=1e-10)
    assert torch.allclose(D, torch.einsum("bop,bop->op", J, J), atol=1e-12, rtol=1e-10)

    out_dim = 1
    J1 = J[:, out_dim]
    JTrhs1, H1, D1 = anchored.analytic_normal_equations_from_cache(cache, rhs[:, out_dim], out_dim=out_dim)
    assert torch.allclose(JTrhs1[0], rhs[:, out_dim] @ J1, atol=1e-12, rtol=1e-10)
    assert torch.allclose(H1[0], J1.t() @ J1, atol=1e-12, rtol=1e-10)
    assert torch.allclose(D1[0], (J1 * J1).sum(dim=0), atol=1e-12, rtol=1e-10)


def test_segment_block_normal_matches_anchored_jacobian_blocks():
    anchored, _ = _make_models()
    B = 6
    x = torch.randn(B, anchored.Nx_size, dtype=anchored.dtype, device=anchored.device)
    y = torch.zeros(B, anchored.Nout_size, dtype=anchored.dtype, device=anchored.device)
    seg = torch.arange(anchored.num_segments, device=anchored.device)
    cache = anchored.build_cache((x, y), seg)
    weights = torch.linspace(
        0.4, 1.6, B * anchored.Nout_size,
        dtype=anchored.dtype,
        device=anchored.device,
    ).reshape(B, anchored.Nout_size)
    cache["sample_weights"] = weights
    cache["row_weight_scalar"] = 0.7
    cache["segment_block_chunk_rows"] = 2

    out = anchored.segment_block_normal_from_cache(cache)
    assert out is not None
    assert torch.equal(out["segments"], seg)

    J = anchored.analytic_jacobian_from_cache(cache)
    Pseg = cache["Pseg"]
    ref = torch.empty_like(out["blocks"])
    scaled_weights = 0.7 * weights
    for o in range(anchored.Nout_size):
        for s in range(cache["S"]):
            cols = J[:, o, s * Pseg:(s + 1) * Pseg]
            ref[o, s] = torch.einsum("b,bp,bq->pq", scaled_weights[:, o], cols, cols)
    ref = ref / float(B * anchored.Nout_size)

    assert torch.allclose(out["blocks"], ref, atol=1e-12, rtol=1e-10)
