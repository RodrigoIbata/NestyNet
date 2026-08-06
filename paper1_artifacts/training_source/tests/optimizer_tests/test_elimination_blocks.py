# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Schur elimination of block-diagonal variable blocks.

These tests pin the algebra rather than the implementation: the reduced
operator, reduced right-hand side and recovered block step are each checked
against an independently assembled joint Gauss-Newton system.  They also cover
the numerical point that motivated the shared implementation, namely that the
reduced row weight must stay positive when the eliminated coordinates absorb
nearly all of a row's residual freedom.
"""
import pytest
import torch

from nestynet.optimizer.elimination import (
    GroupNuisanceBlock,
    LatentInputBlock,
    ReducedOperator,
)

torch.set_default_dtype(torch.float64)
RT = torch.float64


def _fixture(seed=7, B=60, Nx=3, P=5):
    g = torch.Generator().manual_seed(seed)
    jth = torch.randn(B, P, generator=g, dtype=RT)
    jx = torch.randn(B, Nx, generator=g, dtype=RT)
    sy2 = (0.1 + torch.rand(B, generator=g, dtype=RT)) ** 2
    r0 = torch.randn(B, generator=g, dtype=RT)
    dx = 0.3 * torch.randn(B, Nx, generator=g, dtype=RT)
    L = 0.4 * torch.randn(B, Nx, Nx, generator=g, dtype=RT)
    x_cov = L @ L.transpose(1, 2) + 0.2 * torch.eye(Nx, dtype=RT)
    return g, jth, jx, sy2, r0, dx, x_cov


def _operator(block, jth, P):
    return ReducedOperator(
        block=block,
        jvp=lambda v: jth @ v,
        vjp=lambda w: jth.transpose(0, 1) @ w,
        n_params=P,
        dense_jacobian=jth,
    )


def test_latent_block_matches_explicit_odr_algebra():
    """The reduced system equals the hand-assembled ODR normal equations."""
    _g, jth, jx, sy2, r0, dx, x_cov = _fixture()
    B, Nx = jx.shape
    P = jth.shape[1]

    eye = torch.eye(Nx, dtype=RT)
    floor = max(1e-30, 1e-12 * float(x_cov.diagonal(dim1=-2, dim2=-1).clamp(min=0).mean()))
    cov_inv = torch.linalg.inv(x_cov + floor * eye)
    M = (jx[:, :, None] * jx[:, None, :]) / sy2[:, None, None] + cov_inv
    Minv = torch.linalg.inv(M)
    leverage = torch.einsum("bi,bij,bj->b", jx, Minv, jx) / sy2
    seff_inv = (1.0 - leverage) / sy2
    A_ref = torch.einsum("bp,b,bq->pq", jth, seff_inv, jth)
    corr = torch.einsum("bi,bij,bjk,bk->b", jx, Minv, cov_inv, dx) / sy2
    g_ref = torch.einsum("bp,b->p", jth, seff_inv * r0 + corr)

    step = torch.randn(P, generator=torch.Generator().manual_seed(11), dtype=RT)
    resid = r0 - jth @ step
    rhs = jx * (resid / sy2)[:, None] - torch.einsum("bij,bj->bi", cov_inv, dx)
    ddx_ref = torch.einsum("bij,bj->bi", Minv, rhs)

    block = LatentInputBlock(grad_x=jx, weights=1.0 / sy2, x_cov=x_cov, delta_x=dx)
    op = _operator(block, jth, P)

    assert op.has_dense
    assert torch.allclose(op.dense(), A_ref, atol=1e-9)
    assert torch.allclose(op.reduced_rhs(r0), g_ref, atol=1e-9)
    assert torch.allclose(op.recover_block_step(r0, step), ddx_ref, atol=1e-12)


def test_matvec_and_diag_agree_with_dense():
    """Matrix-free application and the diagonal agree with the explicit matrix."""
    g, jth, jx, sy2, r0, dx, x_cov = _fixture()
    P = jth.shape[1]
    block = LatentInputBlock(grad_x=jx, weights=1.0 / sy2, x_cov=x_cov, delta_x=dx)
    op = _operator(block, jth, P)
    dense = op.dense()

    v = torch.randn(P, generator=g, dtype=RT)
    assert torch.allclose(op.matvec(v), dense @ v, atol=1e-12)
    assert torch.allclose(op.diag(), torch.diag(dense), atol=1e-12)

    columns = torch.randn(P, 3, generator=g, dtype=RT)
    assert torch.allclose(op.matmat(columns), dense @ columns, atol=1e-12)


def test_reduced_weight_stays_positive_when_latent_absorbs_the_row():
    """Large input errors must not produce a negative (indefinite) row weight.

    With ``Sigma_x`` huge the latent coordinates absorb almost all of each
    row's freedom, so the leverage approaches one and the naive
    ``(1 - leverage) / sigma^2`` form cancels catastrophically.  The Woodbury
    form used by the block is a ratio of positive quantities and cannot.
    """
    _g, _jth, jx, sy2, _r0, _dx, _cov = _fixture()
    B, Nx = jx.shape
    huge = 1e10 * torch.eye(Nx, dtype=RT).expand(B, Nx, Nx).contiguous()

    block = LatentInputBlock(grad_x=jx, weights=1.0 / sy2, x_cov=huge)
    exact = block.reduced_weight_vector()

    eye = torch.eye(Nx, dtype=RT)
    M = (jx[:, :, None] * jx[:, None, :]) / sy2[:, None, None] + torch.linalg.inv(huge + 1e-2 * eye)
    leverage = torch.einsum("bi,bij,bj->b", jx, torch.linalg.inv(M), jx) / sy2
    naive = (1.0 - leverage) / sy2

    assert block.reduced_weight_is_exact
    assert bool((exact > 0).all()), "Woodbury reduced weight must stay positive"
    assert int((naive < 0).sum()) > 0, "fixture should exercise the cancelling regime"


def test_group_block_with_one_row_per_group_equals_latent_block():
    """A group block whose groups hold a single row is the latent-input case."""
    _g, jth, jx, sy2, r0, dx, x_cov = _fixture()
    B, Nx = jx.shape
    P = jth.shape[1]
    eye = torch.eye(Nx, dtype=RT)
    floor = max(1e-30, 1e-12 * float(x_cov.diagonal(dim1=-2, dim2=-1).clamp(min=0).mean()))
    cov_inv = torch.linalg.inv(x_cov + floor * eye)

    latent = LatentInputBlock(grad_x=jx, weights=1.0 / sy2, x_cov=x_cov, delta_x=dx)
    grouped = GroupNuisanceBlock(
        grad_nuisance=jx,
        weights=1.0 / sy2,
        group_index=torch.arange(B),
        prior_precision=cov_inv,
        current_values=dx,
    )

    assert grouped.has_diagonal_reduced_weight
    op_latent = _operator(latent, jth, P)
    op_group = _operator(grouped, jth, P)
    assert torch.allclose(op_latent.dense(), op_group.dense(), atol=1e-10)
    assert torch.allclose(op_latent.reduced_rhs(r0), op_group.reduced_rhs(r0), atol=1e-10)


def test_multi_row_groups_match_brute_force_joint_schur():
    """Genuine multi-row groups reproduce the full joint Schur complement."""
    g, jth, _jx, sy2, r0, _dx, _cov = _fixture()
    B = jth.shape[0]
    P = jth.shape[1]
    G, k = 6, 2

    group_index = torch.randint(0, G, (B,), generator=g)
    jz = torch.randn(B, k, generator=g, dtype=RT)
    prior = 0.5 * torch.eye(k, dtype=RT).expand(G, k, k).contiguous()
    z0 = 0.2 * torch.randn(G, k, generator=g, dtype=RT)

    block = GroupNuisanceBlock(
        grad_nuisance=jz, weights=1.0 / sy2, group_index=group_index,
        prior_precision=prior, n_groups=G, current_values=z0,
    )
    op = ReducedOperator(
        block=block,
        jvp=lambda v: jth @ v,
        vjp=lambda w: jth.transpose(0, 1) @ w,
        n_params=P,
    )

    # Multi-row groups couple rows, so no diagonal weight vector exists and the
    # explicit routes must decline rather than silently return something wrong.
    assert not block.has_diagonal_reduced_weight
    assert not op.has_dense
    with pytest.raises(RuntimeError):
        op.dense()

    H_tt = torch.einsum("bp,b,bq->pq", jth, 1.0 / sy2, jth)
    H_tz = torch.zeros(P, G, k, dtype=RT)
    H_zz = torch.zeros(G, k, k, dtype=RT)
    g_z = torch.zeros(G, k, dtype=RT)
    for i in range(B):
        w = 1.0 / sy2[i]
        H_tz[:, group_index[i], :] += (jth[i][:, None] * jz[i][None, :]) * w
        H_zz[group_index[i]] += (jz[i][:, None] * jz[i][None, :]) * w
        g_z[group_index[i]] += jz[i] * r0[i] * w
    H_zz = H_zz + prior
    g_z = g_z - torch.einsum("gij,gj->gi", prior, z0)

    H_tz_flat = H_tz.reshape(P, G * k)
    H_zz_block = torch.block_diag(*[H_zz[j] for j in range(G)])
    S_ref = H_tt - H_tz_flat @ torch.linalg.solve(H_zz_block, H_tz_flat.transpose(0, 1))
    g_ref = torch.einsum("bp,b->p", jth, r0 / sy2) - H_tz_flat @ torch.linalg.solve(
        H_zz_block, g_z.reshape(-1)
    )

    S_new = torch.stack([op.matvec(torch.eye(P, dtype=RT)[:, j]) for j in range(P)], dim=1)
    assert torch.allclose(S_new, S_ref, atol=1e-10)
    assert torch.allclose(op.reduced_rhs(r0), g_ref, atol=1e-10)


def test_hutchinson_diagonal_is_close_to_exact():
    """The estimated damping diagonal tracks the exact one and stays positive."""
    _g, jth, jx, sy2, _r0, dx, x_cov = _fixture()
    P = jth.shape[1]
    block = LatentInputBlock(grad_x=jx, weights=1.0 / sy2, x_cov=x_cov, delta_x=dx)
    exact = torch.diag(_operator(block, jth, P).dense())

    estimated = ReducedOperator(
        block=block,
        jvp=lambda v: jth @ v,
        vjp=lambda w: jth.transpose(0, 1) @ w,
        n_params=P,
        diag_probes=512,
        diag_seed=3,
    ).diag()

    assert bool((estimated > 0).all())
    assert float(((estimated - exact).abs() / exact).max()) < 0.5


def test_zero_input_covariance_pins_the_latent_coordinates():
    """A zero declared input covariance reduces to ordinary weighted least squares."""
    _g, jth, jx, sy2, r0, _dx, _cov = _fixture()
    B, Nx = jx.shape
    P = jth.shape[1]
    zero_cov = torch.zeros(B, Nx, Nx, dtype=RT)

    block = LatentInputBlock(grad_x=jx, weights=1.0 / sy2, x_cov=zero_cov)
    op = _operator(block, jth, P)

    assert torch.allclose(block.reduced_weight_vector(), 1.0 / sy2, rtol=1e-6)
    assert torch.allclose(
        op.dense(), torch.einsum("bp,b,bq->pq", jth, 1.0 / sy2, jth), rtol=1e-6
    )
    assert float(op.recover_block_step(r0, torch.zeros(P, dtype=RT)).abs().max()) < 1e-8


def test_shape_validation_rejects_inconsistent_inputs():
    """Malformed blocks fail loudly at construction rather than silently."""
    jx = torch.randn(10, 2, dtype=RT)
    cov = torch.eye(2, dtype=RT).expand(10, 2, 2).contiguous()

    with pytest.raises(ValueError):
        LatentInputBlock(grad_x=jx, weights=torch.ones(9, dtype=RT), x_cov=cov)

    with pytest.raises(ValueError):
        GroupNuisanceBlock(
            grad_nuisance=jx, weights=torch.ones(10, dtype=RT),
            group_index=torch.zeros(9, dtype=torch.long),
            prior_precision=torch.eye(2, dtype=RT),
        )

    with pytest.raises(ValueError):
        GroupNuisanceBlock(
            grad_nuisance=jx, weights=torch.ones(10, dtype=RT),
            group_index=torch.arange(10) % 4,
            prior_precision=torch.eye(2, dtype=RT),
            n_groups=2,
        )
