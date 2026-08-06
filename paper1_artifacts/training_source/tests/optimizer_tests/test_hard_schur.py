# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import pytest
import torch

from nestynet.optimizer.predictive_lm.hard_schur import (
    ComplementBlockMetric,
    HardSchurOperatorContext,
    HardSchurRitzConfig,
    HardSchurSelection,
    complement_block_preconditioner,
    select_hard_parameter_blocks,
    solve_hard_schur_system,
)
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin
from nestynet.optimizer.predictive_lm.spla import SPLAMixin
from nestynet.optimizer.predictive_lm.spla_geometry import (
    AtomicHingeDescriptor,
    HingeChannelGeometry,
)
from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock
from nestynet.optimizer.predictive_lm.spla_products import (
    SPLAProductContext,
    SPLAWeightedJacobianBatch,
    SPLAWeightedProductBatch,
)


def _random_spd(n: int, *, dtype=torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1234 + n)
    M = torch.randn(n + 5, n, dtype=dtype, generator=gen)
    A = M.mT @ M
    A = A + torch.diag(torch.linspace(0.2, 2.0, n, dtype=dtype))
    return 0.5 * (A + A.mT)


def test_hard_schur_dense_spd_oracle_noncontiguous_hard_set():
    n = 10
    A = _random_spd(n)
    b = torch.linspace(-0.7, 1.2, n, dtype=A.dtype)
    hard = torch.tensor([1, 7, 3], dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask.index_fill_(0, hard, False)
    comp = torch.arange(n, dtype=torch.long)[mask]
    AHH = A.index_select(0, hard).index_select(1, hard)
    ACC = A.index_select(0, comp).index_select(1, comp)
    ACH = A.index_select(0, comp).index_select(1, hard)
    AHC = A.index_select(0, hard).index_select(1, comp)
    S = ACC - ACH @ torch.linalg.solve(AHH, AHC)
    assert torch.allclose(S, S.mT, atol=1e-12, rtol=1e-12)
    assert torch.linalg.eigvalsh(S).min() > 0
    L = torch.linalg.cholesky(AHH)

    result = solve_hard_schur_system(
        lambda x: A @ x,
        b,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=L,
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=50,
        true_residual_every=1,
    )

    expected = torch.linalg.solve(A, b)
    assert torch.allclose(result.x, expected, atol=1e-10, rtol=1e-10)
    assert result.full_relres < 1e-10
    assert result.hard_relres < 1e-10


def test_hard_schur_context_matches_explicit_reduced_schur_operator():
    n = 11
    A = _random_spd(n)
    hard = torch.tensor([8, 1, 5, 3], dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask.index_fill_(0, hard, False)
    comp = torch.arange(n, dtype=torch.long)[mask]
    AHH = A.index_select(0, hard).index_select(1, hard)
    ACC = A.index_select(0, comp).index_select(1, comp)
    ACH = A.index_select(0, comp).index_select(1, hard)
    AHC = A.index_select(0, hard).index_select(1, comp)
    S = ACC - ACH @ torch.linalg.solve(AHH, AHC)

    ctx = HardSchurOperatorContext(
        lambda x: A @ x,
        n=n,
        dtype=A.dtype,
        device=A.device,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=torch.linalg.cholesky(AHH),
    )

    v = torch.linspace(-0.4, 0.7, int(comp.numel()), dtype=A.dtype)
    V = torch.stack((v, torch.cos(torch.arange(int(comp.numel()), dtype=A.dtype))), dim=1)
    assert torch.allclose(ctx.S_mv(v), S @ v, atol=1e-11, rtol=1e-11)
    assert torch.allclose(ctx.S_mv(V), S @ V, atol=1e-11, rtol=1e-11)
    assert ctx.schur_matvecs == 2
    assert ctx.schur_matvec_columns == 3
    assert ctx.full_A_apps == 4

    lift = ctx.harmonic_lift(v)
    assert torch.allclose(ctx.restrict_complement(lift), v, atol=0.0, rtol=0.0)
    assert torch.linalg.vector_norm(ctx.restrict_hard(A @ lift)) < 1e-10


def test_hard_schur_reduced_ritz_sidecar_admits_exact_outliers():
    dtype = torch.float64
    diag = torch.tensor([1.0, 1.0e-2, 1.0, 1.2, 0.9, 25.0], dtype=dtype)
    A = torch.diag(diag)
    b = torch.tensor([0.25, 1.0, 0.2, -0.1, 0.3, -1.0], dtype=dtype)
    hard = torch.tensor([0], dtype=torch.long)
    comp = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)

    result = solve_hard_schur_system(
        lambda x: A @ x,
        b,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=torch.ones(1, 1, dtype=dtype),
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=20,
        true_residual_every=1,
        ritz_config=HardSchurRitzConfig(
            enable=True,
            rank_cap=2,
            dense_nmax=16,
            theta_low=0.5,
            theta_high=2.0,
            residual_tol=1e-10,
            rank_tol=1e-12,
        ),
    )

    assert result.ritz_rank == 2
    assert result.ritz_candidate_rank == int(comp.numel())
    assert result.ritz_rank_after_B == int(comp.numel())
    assert result.ritz_admitted_rank == 2
    assert result.ritz_residual_max is not None and result.ritz_residual_max < 1e-10
    assert result.balancing_used is True
    assert result.full_relres < 1e-10
    torch.testing.assert_close(result.x, torch.linalg.solve(A, b), rtol=1e-10, atol=1e-10)


def test_hard_schur_reduced_ritz_rank_reveals_duplicate_trial_columns():
    dtype = torch.float64
    A = torch.diag(torch.tensor([1.0, 1.0e-2, 1.0], dtype=dtype))
    b = torch.tensor([0.0, 1.0, 0.0], dtype=dtype)
    hard = torch.tensor([0], dtype=torch.long)
    comp = torch.tensor([1, 2], dtype=torch.long)

    result = solve_hard_schur_system(
        lambda x: A @ x,
        b,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=torch.ones(1, 1, dtype=dtype),
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=10,
        true_residual_every=1,
        ritz_config=HardSchurRitzConfig(
            enable=True,
            rank_cap=1,
            dense_nmax=0,
            oversample=0,
            random_cols=0,
            sweeps=0,
            krylov_dim=2,
            theta_low=0.5,
            theta_high=2.0,
            residual_tol=1e-10,
            rank_tol=1e-12,
        ),
    )

    assert result.ritz_candidate_rank == 2
    assert result.ritz_rank_after_B == 1
    assert result.ritz_rank == 1
    assert result.ritz_admitted_rank == 1
    assert result.full_relres < 1e-10


def test_hard_schur_stopping_uses_full_rhs_norm_not_reduced_rhs_norm():
    dtype = torch.float64
    A = torch.eye(2, dtype=dtype)
    b = torch.tensor([1.0e6, 0.5], dtype=dtype)
    hard = torch.tensor([0], dtype=torch.long)
    comp = torch.tensor([1], dtype=torch.long)

    result = solve_hard_schur_system(
        lambda x: A @ x,
        b,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=torch.ones(1, 1, dtype=dtype),
        rtol=1.0e-6,
        atol=0.0,
        minit=0,
        maxit=10,
        true_residual_every=1,
    )

    assert result.iterations == 0
    assert result.full_relres < 1.0e-6
    assert result.true_schur_relres < 1.0e-6


def test_hard_schur_uses_correction_formula_for_nonzero_x0():
    n = 12
    A = _random_spd(n)
    b = torch.randn(n, dtype=A.dtype, generator=torch.Generator().manual_seed(44))
    x0 = torch.randn(n, dtype=A.dtype, generator=torch.Generator().manual_seed(45))
    hard = torch.tensor([0, 4, 9, 10], dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask.index_fill_(0, hard, False)
    comp = torch.arange(n, dtype=torch.long)[mask]
    AHH = A.index_select(0, hard).index_select(1, hard)

    result = solve_hard_schur_system(
        lambda x: A @ x,
        b,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=torch.linalg.cholesky(AHH),
        x0=x0,
        rtol=1e-12,
        maxit=60,
        true_residual_every=1,
    )

    expected = torch.linalg.solve(A, b)
    assert torch.allclose(result.x, expected, atol=1e-10, rtol=1e-10)
    assert torch.linalg.vector_norm(b - A @ result.x) / torch.linalg.vector_norm(b) < 1e-10


def test_hard_schur_uses_supplied_initial_residual_without_recomputing_x0():
    n = 9
    A = _random_spd(n)
    b = torch.randn(n, dtype=A.dtype, generator=torch.Generator().manual_seed(47))
    x0 = torch.randn(n, dtype=A.dtype, generator=torch.Generator().manual_seed(48))
    r0 = b - A @ x0
    hard = torch.tensor([1, 3, 8], dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask.index_fill_(0, hard, False)
    comp = torch.arange(n, dtype=torch.long)[mask]
    AHH = A.index_select(0, hard).index_select(1, hard)
    x0_calls = 0

    def A_mv(v):
        nonlocal x0_calls
        if v.dim() == 1 and torch.allclose(v, x0, atol=0.0, rtol=0.0):
            x0_calls += 1
        return A @ v

    result = solve_hard_schur_system(
        A_mv,
        b,
        hard_indices=hard,
        complement_indices=comp,
        hard_cholesky=torch.linalg.cholesky(AHH),
        x0=x0,
        initial_residual=r0,
        rtol=1e-12,
        maxit=60,
        true_residual_every=1,
    )

    assert x0_calls == 0
    assert torch.allclose(result.x, torch.linalg.solve(A, b), atol=1e-10, rtol=1e-10)


def test_hard_schur_rejects_wrong_hard_factor_by_full_residual_certificate():
    n = 8
    A = _random_spd(n)
    b = torch.randn(n, dtype=A.dtype, generator=torch.Generator().manual_seed(46))
    hard = torch.tensor([0, 3, 5], dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask.index_fill_(0, hard, False)
    comp = torch.arange(n, dtype=torch.long)[mask]
    AHH = A.index_select(0, hard).index_select(1, hard)
    wrong_L = torch.linalg.cholesky(2.0 * AHH)

    with pytest.raises(RuntimeError, match="final full residual failed"):
        solve_hard_schur_system(
            lambda x: A @ x,
            b,
            hard_indices=hard,
            complement_indices=comp,
            hard_cholesky=wrong_L,
            rtol=1e-12,
            atol=0.0,
            minit=0,
            maxit=60,
            true_residual_every=1,
            residual_safety_factor=2.0,
        )


def test_streamed_principal_normal_matches_explicit_selected_block_with_scaling_and_damping():
    dtype = torch.float64
    n = 8
    rows = 13
    gen = torch.Generator().manual_seed(100)
    Jraw = torch.randn(rows, n, dtype=dtype, generator=gen)
    col_scale = torch.linspace(0.5, 1.7, n, dtype=dtype)
    damping = torch.linspace(1.0, 2.0, n, dtype=dtype)
    lam = 0.37
    split = 6
    batch1 = SPLAWeightedJacobianBatch(
        local_jacobian=Jraw[:split],
        local_cols=torch.arange(n),
        solve_cols=torch.arange(n),
        col_scale=col_scale,
    )
    batch2 = SPLAWeightedJacobianBatch(
        local_jacobian=Jraw[split:],
        local_cols=torch.arange(n),
        solve_cols=torch.arange(n),
        col_scale=col_scale,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=lam,
        damping_diag=damping,
        batches=(batch1, batch2),
        dense_oracle=False,
        source="unit_stream",
    )
    idx = torch.tensor([5, 1, 7], dtype=torch.long)

    H = ctx.accumulate_principal_normal(idx, include_damping=True)
    Jeff = Jraw * col_scale.reshape(1, -1)
    expected = Jeff.index_select(1, idx).mT @ Jeff.index_select(1, idx)
    expected = expected + torch.diag((lam * damping.index_select(0, idx)).to(dtype=dtype))
    assert torch.allclose(H, expected, atol=1e-12, rtol=1e-12)


def test_product_batch_principal_normal_matches_explicit_selected_block():
    dtype = torch.float64
    n = 7
    rows = 11
    gen = torch.Generator().manual_seed(101)
    J = torch.randn(rows, n, dtype=dtype, generator=gen)
    damping = torch.linspace(0.8, 1.4, n, dtype=dtype)
    lam = 0.19
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=rows,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
        apply_selected_normal=lambda idx: J.index_select(1, idx.to(dtype=torch.long)).mT
        @ J.index_select(1, idx.to(dtype=torch.long)),
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=lam,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    idx = torch.tensor([6, 0, 3, 2], dtype=torch.long)

    H = ctx.accumulate_principal_normal(idx, include_damping=True)
    expected = J.index_select(1, idx).mT @ J.index_select(1, idx)
    expected = expected + torch.diag(lam * damping.index_select(0, idx))
    assert torch.allclose(H, expected, atol=1e-12, rtol=1e-12)


def test_product_batch_principal_normal_uses_normal_product_chunks():
    dtype = torch.float64
    n = 8
    rows = 12
    gen = torch.Generator().manual_seed(20260625)
    J = torch.randn(rows, n, dtype=dtype, generator=gen)
    calls = {"jz": 0, "normal": 0}

    def apply_jz(Z):
        calls["jz"] += 1
        return J @ Z

    def apply_normal(Z):
        calls["normal"] += 1
        return J.mT @ (J @ Z)

    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=rows,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=apply_jz,
        apply_jt=lambda Y: J.mT @ Y,
        apply_normal=apply_normal,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=torch.ones(n, dtype=dtype),
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product_normal",
    )
    idx = torch.tensor([7, 1, 5, 3, 0], dtype=torch.long)

    H = ctx.accumulate_principal_normal(idx, include_damping=False, product_chunk_cols=2)
    expected = J.index_select(1, idx).mT @ J.index_select(1, idx)
    assert torch.allclose(H, expected, atol=1e-12, rtol=1e-12)
    assert calls["normal"] == 3
    assert calls["jz"] == 0


def test_product_batch_principal_normal_prefers_selected_normal_backend():
    dtype = torch.float64
    n = 9
    rows = 13
    gen = torch.Generator().manual_seed(20260627)
    J = torch.randn(rows, n, dtype=dtype, generator=gen)
    calls = {"jz": 0, "normal": 0, "selected": 0}

    def apply_jz(Z):
        calls["jz"] += 1
        return J @ Z

    def apply_normal(Z):
        calls["normal"] += 1
        return J.mT @ (J @ Z)

    def apply_selected(idx):
        calls["selected"] += 1
        idx = idx.to(dtype=torch.long)
        Js = J.index_select(1, idx)
        return Js.mT @ Js

    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=rows,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=apply_jz,
        apply_jt=lambda Y: J.mT @ Y,
        apply_normal=apply_normal,
        apply_selected_normal=apply_selected,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=torch.ones(n, dtype=dtype),
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product_selected",
    )
    idx = torch.tensor([8, 1, 6, 3], dtype=torch.long)

    H = ctx.accumulate_principal_normal(idx, include_damping=False, product_chunk_cols=2)
    expected = J.index_select(1, idx).mT @ J.index_select(1, idx)
    assert torch.allclose(H, expected, atol=1e-12, rtol=1e-12)
    assert calls["selected"] == 1
    assert calls["normal"] == 0
    assert calls["jz"] == 0
    assert getattr(ctx, "_last_principal_normal_source") == "provider_selected_normal"


def test_hard_block_selection_is_whole_block_deterministic_and_keeps_complement():
    dtype = torch.float64
    b = torch.arange(1, 9, dtype=dtype)
    blocks = (
        SPLAParameterBlock(indices=torch.tensor([0, 2]), identity=("b", 0), normal=2.0 * torch.eye(2, dtype=dtype)),
        SPLAParameterBlock(indices=torch.tensor([1, 3]), identity=("b", 1), normal=5.0 * torch.eye(2, dtype=dtype)),
        SPLAParameterBlock(indices=torch.tensor([4, 5]), identity=("b", 2), normal=7.0 * torch.eye(2, dtype=dtype)),
        SPLAParameterBlock(indices=torch.tensor([6, 7]), identity=("b", 3), normal=3.0 * torch.eye(2, dtype=dtype)),
    )

    selection = select_hard_parameter_blocks(
        blocks,
        b,
        budget=4,
        selector="trace",
        damping_diag=torch.ones(8, dtype=dtype),
        lam=0.0,
    )

    assert selection.reason is None
    assert int(selection.hard_indices.numel()) <= 4
    assert int(selection.complement_indices.numel()) > 0
    assert selection.selected_block_indices == (2, 1)
    assert selection.selected_block_ids == ("('b', 2)", "('b', 1)")


def test_complement_block_preconditioner_solves_selected_complement_blocks():
    dtype = torch.float64
    H0 = torch.tensor([[3.0, 0.2], [0.2, 2.0]], dtype=dtype)
    H1 = torch.tensor([[4.0]], dtype=dtype)
    blocks = (
        SPLAParameterBlock(indices=torch.tensor([0, 1]), identity=("c", 0), normal=H0, chol=torch.linalg.cholesky(H0)),
        SPLAParameterBlock(indices=torch.tensor([2]), identity=("c", 1), normal=H1, chol=torch.linalg.cholesky(H1)),
    )
    pre = complement_block_preconditioner(
        blocks,
        (0, 1),
        torch.tensor([0, 1, 2], dtype=torch.long),
        dtype=dtype,
        device=torch.device("cpu"),
        tiny=1e-30,
    )
    rhs = torch.tensor([1.0, -2.0, 4.0], dtype=dtype)
    assert isinstance(pre, ComplementBlockMetric)
    out = pre(rhs)
    expected = torch.cat((torch.linalg.solve(H0, rhs[:2]), torch.linalg.solve(H1, rhs[2:].reshape(1, 1)).reshape(-1)))
    assert torch.allclose(out, expected, atol=1e-12, rtol=1e-12)
    assert torch.allclose(pre.solve(rhs), expected, atol=1e-12, rtol=1e-12)
    expected_mv = torch.cat((H0 @ rhs[:2], H1 @ rhs[2:].reshape(1, 1).reshape(-1)))
    assert torch.allclose(pre.matvec(rhs), expected_mv, atol=1e-12, rtol=1e-12)

    ctx = HardSchurOperatorContext(
        lambda x: x,
        n=4,
        dtype=dtype,
        device=torch.device("cpu"),
        hard_indices=torch.tensor([3], dtype=torch.long),
        complement_indices=torch.tensor([0, 1, 2], dtype=torch.long),
        hard_cholesky=torch.ones(1, 1, dtype=dtype),
        complement_metric=pre,
    )
    assert torch.allclose(ctx.B_R_solve(rhs), expected, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ctx.B_R_matvec(rhs), expected_mv, atol=1e-12, rtol=1e-12)


def test_spla_hard_schur_route_uses_zero_collision_rank_production_path():
    dtype = torch.float64
    n = 6
    rows = 15
    gen = torch.Generator().manual_seed(2026)
    J = torch.randn(rows, n, dtype=dtype, generator=gen)
    damping = torch.linspace(1.0, 1.5, n, dtype=dtype)
    lam = 0.41
    A = J.mT @ J + torch.diag(lam * damping)
    b = torch.randn(n, dtype=dtype, generator=gen)

    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=rows,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
        apply_selected_normal=lambda idx: J.index_select(1, idx.to(dtype=torch.long)).mT
        @ J.index_select(1, idx.to(dtype=torch.long)),
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=lam,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    block_indices = (
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([2, 3], dtype=torch.long),
        torch.tensor([4, 5], dtype=torch.long),
    )
    blocks = []
    for i, idx in enumerate(block_indices):
        H = A.index_select(0, idx).index_select(1, idx)
        blocks.append(
            SPLAParameterBlock(
                indices=idx,
                identity=("seg", i),
                normal=H,
                chol=torch.linalg.cholesky(H),
            )
        )

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": lam,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": tuple(blocks),
                "iter": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-10
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_block_enable = False
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return ctx

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state["controller_decision"] = (stage, decision, details)

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=50,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )

    assert out is not None
    x, (its, relres) = out
    assert fake.state["spla_route_label"] == "hard_schur"
    assert fake.state["spla_route_certified"] is True
    assert fake.state["spla_spectral_status"] == "none"
    assert fake.state["spla_route_status"] == "hard_schur_exact_elimination"
    assert fake.state["spla_solve_status"] == "final_residual_certified"
    assert fake.state["spla_linear_status"] == "residual_certified"
    assert fake.state["spla_hard_schur_used"] is True
    assert fake.state["spla_hard_route_backend_kind"] == "provider_selected_normal"
    assert fake.state["spla_hard_route_backend_production"] is True
    assert fake.state["spla_hard_route_backend_allowed"] is True
    assert fake.state["spla_hard_schur_principal_assembly_source"] == "provider_selected_normal"
    assert fake.state["spla_hard_schur_principal_assembly_columns"] == 2
    assert fake.state["spla_hard_schur_principal_column_equivalent_products"] == pytest.approx(1.0)
    assert fake.state["spla_hard_schur_ritz_rank"] == 0
    assert fake.state["spla_hard_schur_hard_parameters"] == 2
    assert int(its.item()) >= 0
    assert float(relres.item()) < 1e-10
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=1e-10, rtol=1e-10)


def test_spla_hard_schur_route_reports_reduced_ritz_rank():
    dtype = torch.float64
    n = 4
    A = torch.eye(n, dtype=dtype)
    A[1, 2] = A[2, 1] = 0.9
    J = torch.linalg.cholesky(A).mT
    damping = torch.zeros(n, dtype=dtype)
    lam = 0.0
    b = torch.tensor([10.0, 1.0, -1.0, 0.25], dtype=dtype)

    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=lam,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    blocks = tuple(
        SPLAParameterBlock(
            indices=torch.tensor([i], dtype=torch.long),
            identity=("seg", i),
            normal=A[i : i + 1, i : i + 1],
            chol=torch.linalg.cholesky(A[i : i + 1, i : i + 1]),
        )
        for i in range(n)
    )

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": lam,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 1
            self.spla_hard_schur_selector = "rhs"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-10
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_route_allow_generic_products = True
            self.spla_hard_schur_ritz_enable = True
            self.spla_hard_schur_ritz_rank_cap = 2
            self.spla_generic_ritz_dense_nmax = 16
            self.spla_projected_theta_low = 0.5
            self.spla_projected_theta_high = 1.5
            self.spla_projected_residual_tol = 1e-10
            self.spla_collision_rank_tol = 1e-12
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return ctx

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state["controller_decision"] = (stage, decision, details)

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=30,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )

    assert out is not None
    x, (_its, relres) = out
    assert fake.state["spla_hard_schur_hard_parameters"] == 1
    assert fake.state["spla_hard_schur_ritz_rank"] == 2
    assert fake.state["spla_hard_schur_ritz_admitted_rank"] == 2
    assert fake.state["spla_r_used"] == 2
    assert fake.state["spla_balancing_used"] is True
    assert fake.state["spla_branch"] == "hard_schur_reduced_ritz_balancing"
    assert float(relres.item()) < 1e-10
    assert torch.allclose(x, torch.linalg.solve(A, b), atol=1e-10, rtol=1e-10)


def test_spla_hard_schur_selection_uses_correction_residual_for_nonzero_x0():
    dtype = torch.float64
    n = 4
    A = torch.eye(n, dtype=dtype)
    b = torch.tensor([10.0, 10.0, 1.0, 1.0], dtype=dtype)
    r0 = torch.tensor([1.0, 1.0, 10.0, 10.0], dtype=dtype)
    x0 = b - r0
    J = torch.eye(n, dtype=dtype)
    damping = torch.zeros(n, dtype=dtype)
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    blocks = (
        SPLAParameterBlock(
            indices=torch.tensor([0, 1], dtype=torch.long),
            identity=("seg", 0),
            normal=torch.eye(2, dtype=dtype),
            chol=torch.eye(2, dtype=dtype),
        ),
        SPLAParameterBlock(
            indices=torch.tensor([2, 3], dtype=torch.long),
            identity=("seg", 1),
            normal=torch.eye(2, dtype=dtype),
            chol=torch.eye(2, dtype=dtype),
        ),
    )

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 7,
                "naccept": 3,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "rhs"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-12
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_route_allow_generic_products = True
            self.spla_hard_block_enable = False
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return ctx

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state["controller_decision"] = (stage, decision, details)

    fake = FakeSPLA()
    x0_A_calls = 0

    def A_mv(v):
        nonlocal x0_A_calls
        if v.dim() == 1 and torch.allclose(v, x0, atol=0.0, rtol=0.0):
            x0_A_calls += 1
        return A @ v

    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        A_mv,
        b,
        n=n,
        x0=x0,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )

    assert out is not None
    assert fake.state["spla_hard_schur_selection_rhs_source"] == "initial_residual"
    assert fake.state["spla_hard_schur_selection_rhs_A_apps"] == 1
    assert fake.state["spla_hard_schur_selected_block_ids"] == ("('seg', 1)",)
    assert fake.state["spla_hard_schur_cache_status"] == "miss_initial"
    assert fake.state["spla_hard_schur_cache_reuse_enabled"] is True
    assert fake.state["spla_hard_schur_cache_principal_hit"] is False
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 1
    assert fake.state["spla_hard_schur_cache_key"]
    first_key = fake.state["spla_hard_schur_cache_key"]

    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        A_mv,
        b,
        n=n,
        x0=x0,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )

    assert out is not None
    assert x0_A_calls == 2
    assert fake.state["spla_hard_schur_cache_key"] == first_key
    assert fake.state["spla_hard_schur_cache_previous_key"] == first_key
    assert fake.state["spla_hard_schur_cache_status"] == "hit"
    assert fake.state["spla_hard_schur_cache_selection_hit"] is True
    assert fake.state["spla_hard_schur_cache_principal_hit"] is True
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 0
    assert fake.state["spla_hard_schur_principal_reuse_count"] == 1
    assert fake.state["spla_hard_schur_cache_invalidated"] is False


def test_spla_hard_schur_reuses_undamped_principal_across_lambda_retry():
    dtype = torch.float64
    n = 6
    rows = 12
    gen = torch.Generator().manual_seed(202702)
    J = torch.randn(rows, n, dtype=dtype, generator=gen)
    damping = torch.linspace(0.8, 1.4, n, dtype=dtype)
    b = torch.randn(n, dtype=dtype, generator=gen)
    block_indices = (
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([2, 3], dtype=torch.long),
        torch.tensor([4, 5], dtype=torch.long),
    )

    def make_ctx(lam: float) -> SPLAProductContext:
        batch = SPLAWeightedProductBatch(
            n=n,
            row_count=rows,
            solve_cols=torch.arange(n),
            col_scale=torch.ones(n, dtype=dtype),
            apply_jz=lambda Z: J @ Z,
            apply_jt=lambda Y: J.mT @ Y,
        )
        return SPLAProductContext(
            n=n,
            dtype=dtype,
            device=torch.device("cpu"),
            lam=float(lam),
            damping_diag=damping,
            product_batches=(batch,),
            dense_oracle=False,
            source="unit_product",
        )

    class CountingContext:
        def __init__(self):
            self.ctx = make_ctx(0.2)
            self.principal_calls = 0

        def set_lam(self, lam: float):
            self.ctx = make_ctx(float(lam))
            return self

        def __getattr__(self, name):
            return getattr(self.ctx, name)

        def accumulate_principal_normal(self, *args, **kwargs):
            self.principal_calls += 1
            return self.ctx.accumulate_principal_normal(*args, **kwargs)

    counter = CountingContext()
    blocks = []
    A0 = J.mT @ J + torch.diag(0.2 * damping)
    for i, idx in enumerate(block_indices):
        H = A0.index_select(0, idx).index_select(1, idx)
        blocks.append(
            SPLAParameterBlock(
                indices=idx,
                identity=("seg", i),
                normal=H,
                chol=torch.linalg.cholesky(H),
            )
        )

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": 0.2,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": tuple(blocks),
                "iter": 11,
                "naccept": 4,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-11
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_route_allow_generic_products = True
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return counter.set_lam(float(self.state["lam"]))

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state["controller_decision"] = (stage, decision, details)

    fake = FakeSPLA()

    def A_mv(v):
        lam = float(fake.state["lam"])
        A = J.mT @ J + torch.diag(lam * damping)
        return A @ v

    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        A_mv,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=40,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )
    assert out is not None
    assert counter.principal_calls == 1
    assert fake.state["spla_hard_schur_cache_status"] == "miss_initial"
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 1
    assert fake.state["spla_hard_schur_cache_misses"] == 1
    first_key = fake.state["spla_hard_schur_cache_key"]

    fake.state["lam"] = 0.9
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        A_mv,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=40,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )
    assert out is not None
    assert counter.principal_calls == 1
    assert fake.state["spla_hard_schur_cache_key"] == first_key
    assert fake.state["spla_hard_schur_cache_status"] == "hit"
    assert fake.state["spla_hard_schur_cache_selection_hit"] is True
    assert fake.state["spla_hard_schur_cache_principal_hit"] is True
    assert fake.state["spla_hard_schur_cache_hits"] == 1
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 0
    assert fake.state["spla_hard_schur_principal_reuse_count"] == 1
    assert fake.state["spla_hard_schur_damping_refactor_count"] == 1
    assert fake.state["spla_hard_schur_cache_invalidated"] is False


def test_spla_hard_schur_invalidates_cached_principal_after_accept():
    dtype = torch.float64
    n = 4
    J = torch.tensor(
        [
            [1.0, 0.2, 0.0, 0.0],
            [0.1, 1.1, 0.0, 0.0],
            [0.0, 0.0, 1.3, 0.2],
            [0.0, 0.0, 0.1, 1.4],
            [0.3, 0.0, 0.2, 0.0],
        ],
        dtype=dtype,
    )
    damping = torch.ones(n, dtype=dtype)
    lam = 0.3
    b = torch.linspace(0.5, 1.1, n, dtype=dtype)
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=int(J.shape[0]),
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=lam,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    A = J.mT @ J + torch.diag(lam * damping)
    blocks = (
        SPLAParameterBlock(
            indices=torch.tensor([0, 1], dtype=torch.long),
            identity=("seg", 0),
            normal=A[:2, :2],
            chol=torch.linalg.cholesky(A[:2, :2]),
        ),
        SPLAParameterBlock(
            indices=torch.tensor([2, 3], dtype=torch.long),
            identity=("seg", 1),
            normal=A[2:, 2:],
            chol=torch.linalg.cholesky(A[2:, 2:]),
        ),
    )
    principal_calls = 0

    class CountingContext:
        def __getattr__(self, name):
            return getattr(ctx, name)

        def accumulate_principal_normal(self, *args, **kwargs):
            nonlocal principal_calls
            principal_calls += 1
            return ctx.accumulate_principal_normal(*args, **kwargs)

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": lam,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 2,
                "naccept": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-12
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_route_allow_generic_products = True
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return CountingContext()

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state["controller_decision"] = (stage, decision, details)

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    assert fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    ) is not None
    first_key = fake.state["spla_hard_schur_cache_key"]
    assert principal_calls == 1

    fake.state["naccept"] = 1
    fake._spla_reset_hard_schur_state()
    assert fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    ) is not None

    assert principal_calls == 2
    assert fake.state["spla_hard_schur_cache_key"] != first_key
    assert fake.state["spla_hard_schur_cache_status"] == "miss_key_changed"
    assert fake.state["spla_hard_schur_cache_invalidated"] is True
    assert fake.state["spla_hard_schur_cache_invalidation_reason"] == "cache_key_changed"
    assert fake.state["spla_hard_schur_cache_invalidations"] == 1
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 1


def test_spla_hard_schur_cost_gate_declines_before_principal_assembly():
    dtype = torch.float64
    n = 4
    A = torch.eye(n, dtype=dtype)
    b = torch.ones(n, dtype=dtype)
    J = torch.eye(n, dtype=dtype)
    damping = torch.zeros(n, dtype=dtype)
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    blocks = (
        SPLAParameterBlock(indices=torch.tensor([0, 1]), identity=("seg", 0), normal=torch.eye(2, dtype=dtype), chol=torch.eye(2, dtype=dtype)),
        SPLAParameterBlock(indices=torch.tensor([2, 3]), identity=("seg", 1), normal=torch.eye(2, dtype=dtype), chol=torch.eye(2, dtype=dtype)),
    )
    principal_calls = 0

    class CountingContext:
        def __getattr__(self, name):
            return getattr(ctx, name)

        def accumulate_principal_normal(self, *args, **kwargs):
            nonlocal principal_calls
            principal_calls += 1
            return ctx.accumulate_principal_normal(*args, **kwargs)

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
                "naccept": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_min_complement_parameters = 0
            self.spla_hard_schur_cost_base_iters = 1
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 1.0e6
            self.spla_hard_route_allow_generic_products = True
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return CountingContext()

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state.setdefault("controller_decisions_seen", []).append((stage, decision, details))

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=lambda X: X,
        provs=[fake.provider],
    )

    assert out is None
    assert principal_calls == 0
    assert fake.state["spla_hard_schur_cost_model_build"] is False
    assert fake.state["spla_hard_schur_cost_model_reason"] == "predicted_base_cheaper"
    assert str(fake.state["spla_hard_schur_fallback_reason"]).startswith("cost_model_declined:")
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 0
    assert any(
        stage == "hard_schur_cost_model" and decision == "decline"
        for stage, decision, _details in fake.state["controller_decisions_seen"]
    )


def test_spla_hard_block_route_wins_before_schur_when_pilot_is_cheaper():
    dtype = torch.float64
    A = torch.diag(torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=dtype))
    b = torch.tensor([1.0, -0.5, 0.25, -0.125], dtype=dtype)
    hard_idx = torch.tensor([0, 1], dtype=torch.long)
    comp_idx = torch.tensor([2, 3], dtype=torch.long)
    hard_chol = torch.linalg.cholesky(A.index_select(0, hard_idx).index_select(1, hard_idx))
    comp_blocks = (
        SPLAParameterBlock(
            indices=torch.tensor([2], dtype=torch.long),
            identity=("comp", 0),
            normal=A[2:3, 2:3],
            chol=torch.linalg.cholesky(A[2:3, 2:3]),
        ),
        SPLAParameterBlock(
            indices=torch.tensor([3], dtype=torch.long),
            identity=("comp", 1),
            normal=A[3:4, 3:4],
            chol=torch.linalg.cholesky(A[3:4, 3:4]),
        ),
    )
    comp_precond = complement_block_preconditioner(
        comp_blocks,
        (0, 1),
        comp_idx,
        dtype=dtype,
        device=torch.device("cpu"),
        tiny=1e-30,
    )

    class FakeSPLA(SPLAMixin, LinearAlgebraMixin):
        def __init__(self):
            self.state = {"lam": 0.0, "iter": 0, "naccept": 0}
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.spla_enable = True
            self.spla_hard_block_enable = True
            self.spla_hard_block_pilot_iters = 4
            self.spla_hard_block_hysteresis = 0.0
            self.spla_flexible = False

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state.setdefault("controller_decisions_seen", []).append((stage, decision, details))

    fake = FakeSPLA()
    fake._spla_timing_reset_last()
    out = fake._spla_try_hard_block_route_after_factor(
        lambda x: A @ x,
        b,
        n=4,
        x0=None,
        rtol_true=1.0e-12,
        atol=0.0,
        maxit_eff=20,
        track=True,
        verbose=False,
        hard_idx=hard_idx,
        comp_idx=comp_idx,
        hard_cholesky=hard_chol,
        comp_precond=comp_precond,
        hard_cost={"T_hard_schur_ms": 1.0e9},
    )

    assert out is not None
    x, (_its, relres) = out
    torch.testing.assert_close(x, torch.linalg.solve(A, b), rtol=1e-10, atol=1e-10)
    assert float(relres.item()) < 1.0e-10
    assert fake.state["spla_hard_block_used"] is True
    assert fake.state["spla_hard_schur_used"] is False
    assert fake.state["spla_hard_block_decision"] == "use_hard_block"
    assert fake.state["spla_hard_block_final_certified"] is True
    assert any(
        stage == "hard_block_sibling" and decision == "use_hard_block"
        for stage, decision, _details in fake.state["controller_decisions_seen"]
    )


def test_spla_hard_route_declines_when_min_complement_would_leave_near_full_hard_set():
    dtype = torch.float64
    n = 4
    A = torch.eye(n, dtype=dtype)
    b = torch.ones(n, dtype=dtype)
    J = torch.eye(n, dtype=dtype)
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=torch.zeros(n, dtype=dtype),
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    blocks = (
        SPLAParameterBlock(indices=torch.tensor([0, 1]), identity=("seg", 0), normal=torch.eye(2, dtype=dtype), chol=torch.eye(2, dtype=dtype)),
        SPLAParameterBlock(indices=torch.tensor([2, 3]), identity=("seg", 1), normal=torch.eye(2, dtype=dtype), chol=torch.eye(2, dtype=dtype)),
    )
    principal_calls = 0

    class CountingContext:
        def __getattr__(self, name):
            return getattr(ctx, name)

        def accumulate_principal_normal(self, *args, **kwargs):
            nonlocal principal_calls
            principal_calls += 1
            return ctx.accumulate_principal_normal(*args, **kwargs)

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            provider = Provider()
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
                "naccept": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = n
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_min_complement_parameters = n
            self.spla_hard_schur_cost_force = False
            self.spla_hard_route_allow_generic_products = True
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return CountingContext()

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state.setdefault("controller_decisions_seen", []).append((stage, decision, details))

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1.0e-12,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=lambda X: X,
        provs=[fake.provider],
    )

    assert out is None
    assert principal_calls == 0
    assert fake.state["spla_hard_schur_used"] is False
    assert fake.state["spla_hard_schur_effective_budget"] == 0
    assert fake.state["spla_hard_schur_fallback_reason"] == "min_complement_parameters_exceeds_solve_size"
    assert fake.state["spla_hard_schur_principal_assembly_count"] == 0


def test_spla_hard_route_declines_generic_products_by_default_before_principal_assembly():
    dtype = torch.float64
    n = 4
    A = torch.eye(n, dtype=dtype)
    b = torch.ones(n, dtype=dtype)
    J = torch.eye(n, dtype=dtype)
    damping = torch.zeros(n, dtype=dtype)
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    blocks = (
        SPLAParameterBlock(
            indices=torch.tensor([0, 1]),
            identity=("seg", 0),
            normal=torch.eye(2, dtype=dtype),
            chol=torch.eye(2, dtype=dtype),
        ),
        SPLAParameterBlock(
            indices=torch.tensor([2, 3]),
            identity=("seg", 1),
            normal=torch.eye(2, dtype=dtype),
            chol=torch.eye(2, dtype=dtype),
        ),
    )
    principal_calls = 0

    class CountingContext:
        def __getattr__(self, name):
            return getattr(ctx, name)

        def accumulate_principal_normal(self, *args, **kwargs):
            nonlocal principal_calls
            principal_calls += 1
            return ctx.accumulate_principal_normal(*args, **kwargs)

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            provider = Provider()
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
                "naccept": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 0
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return CountingContext()

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state.setdefault("controller_decisions_seen", []).append((stage, decision, details))

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )

    assert out is None
    assert principal_calls == 0
    assert fake.state["spla_hard_route_backend_kind"] == "provider_jvp_vjp"
    assert fake.state["spla_hard_route_backend_allowed"] is False
    assert fake.state["spla_hard_route_backend_production"] is False
    assert fake.state["spla_hard_schur_cost_model_build"] is None
    assert str(fake.state["spla_hard_schur_fallback_reason"]).startswith(
        "hard_route_backend_declined:generic_products_disabled_for_hard_route"
    )
    assert any(
        stage == "hard_route_backend" and decision == "decline"
        for stage, decision, _details in fake.state["controller_decisions_seen"]
    )


def test_spla_hard_schur_cost_gate_prices_uncached_principal_by_hard_columns():
    h = 64
    c = 8
    selection = HardSchurSelection(
        hard_indices=torch.arange(h, dtype=torch.long),
        complement_indices=torch.arange(h, h + c, dtype=torch.long),
        selected_block_indices=tuple(range(h)),
        complement_block_indices=tuple(range(h, h + c)),
        selected_block_ids=tuple(f"hard_{i}" for i in range(h)),
        selected_block_scores=tuple(1.0 for _ in range(h)),
        selected_block_sizes=tuple(1 for _ in range(h)),
        selector="trace",
        budget=h,
    )

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {"spla_segment_block_exact": True, "spla_base": "segment_block"}
            self.spla_cost_model_enable = True
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_cost_base_iters = 20
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 0.0
            self.spla_hard_schur_ritz_enable = False
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2

    fake = FakeSPLA()
    build, details = fake._spla_hard_schur_cost_decision(
        n=h + c,
        selection=selection,
        principal_hit=False,
        maxit_eff=20,
        base_precond_available=True,
        validation_probes=1,
    )

    assert build is False
    assert details["reason"] == "predicted_base_cheaper"
    assert details["assembly_floor_used"] is True
    assert details["assembly_floor_ms"] == pytest.approx(float(h))
    assert fake.state["spla_hard_schur_cost_model_assembly_floor_used"] is True
    assert fake.state["spla_hard_schur_cost_model_assembly_ms"] == pytest.approx(float(h))


def test_spla_hard_schur_cost_gate_uses_selected_normal_throughput_history():
    h = 40
    c = 20
    selection = HardSchurSelection(
        hard_indices=torch.arange(h, dtype=torch.long),
        complement_indices=torch.arange(h, h + c, dtype=torch.long),
        selected_block_indices=tuple(range(h)),
        complement_block_indices=tuple(range(h, h + c)),
        selected_block_ids=tuple(f"hard_{i}" for i in range(h)),
        selected_block_scores=tuple(1.0 for _ in range(h)),
        selected_block_sizes=tuple(1 for _ in range(h)),
        selector="trace",
        budget=h,
    )

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {"spla_segment_block_exact": True, "spla_base": "segment_block"}
            self.spla_cost_model_enable = True
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_cost_base_iters = 500
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 0.0
            self.spla_hard_schur_ritz_enable = False
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2
            self._spla_hard_schur_selected_normal_ms_per_column_ema = 0.25

    fake = FakeSPLA()
    build, details = fake._spla_hard_schur_cost_decision(
        n=h + c,
        selection=selection,
        principal_hit=False,
        maxit_eff=500,
        base_precond_available=True,
        validation_probes=0,
        product_backend={"kind": "provider_selected_normal"},
    )

    assert build is True
    assert details["assembly_ms"] == pytest.approx(10.0)
    assert details["assembly_source"] == "selected_normal_throughput"
    assert details["assembly_floor_used"] is False
    assert fake.state["spla_hard_schur_cost_model_assembly_ms"] == pytest.approx(10.0)
    assert fake.state["spla_hard_schur_cost_model_assembly_source"] == "selected_normal_throughput"


def test_spla_hard_schur_cost_gate_requires_base_pcg_history_without_override():
    h = 16
    c = 16
    selection = HardSchurSelection(
        hard_indices=torch.arange(h, dtype=torch.long),
        complement_indices=torch.arange(h, h + c, dtype=torch.long),
        selected_block_indices=(0,),
        complement_block_indices=(1,),
        selected_block_ids=("hard",),
        selected_block_scores=(1.0,),
        selected_block_sizes=(h,),
        selector="trace",
        budget=h,
    )

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {"spla_segment_block_exact": True, "spla_base": "segment_block"}
            self.spla_cost_model_enable = True
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_cost_base_iters = 0
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 0.0
            self.spla_hard_schur_ritz_enable = False
            self.spla_hard_schur_min_base_pcg_iters = 64
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2

    fake = FakeSPLA()
    fake._last_schur_pcg_its = 3
    fake._last_pcg_its = 3
    build, details = fake._spla_hard_schur_cost_decision(
        n=h + c,
        selection=selection,
        principal_hit=False,
        maxit_eff=4 * (h + c),
        base_precond_available=True,
        validation_probes=0,
    )

    assert build is False
    assert details["reason"] == "missing_base_pcg_history"
    assert fake.state["spla_hard_schur_cost_model_base_history_iters"] == 0
    assert fake.state["spla_hard_schur_cost_model_reason"] == "missing_base_pcg_history"


def test_spla_hard_schur_cost_gate_uses_base_history_not_schur_history():
    h = 16
    c = 16
    selection = HardSchurSelection(
        hard_indices=torch.arange(h, dtype=torch.long),
        complement_indices=torch.arange(h, h + c, dtype=torch.long),
        selected_block_indices=(0,),
        complement_block_indices=(1,),
        selected_block_ids=("hard",),
        selected_block_scores=(1.0,),
        selected_block_sizes=(h,),
        selector="trace",
        budget=h,
    )

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {"spla_segment_block_exact": True, "spla_base": "segment_block"}
            self.spla_cost_model_enable = True
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_cost_base_iters = 0
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 0.0
            self.spla_hard_schur_ritz_enable = False
            self.spla_hard_schur_min_base_pcg_iters = 64
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2

    fake = FakeSPLA()
    fake._last_pcg_its = 3
    fake._last_schur_pcg_its = 3
    fake._last_base_pcg_its = 1000
    build, details = fake._spla_hard_schur_cost_decision(
        n=h + c,
        selection=selection,
        principal_hit=False,
        maxit_eff=2000,
        base_precond_available=True,
        validation_probes=0,
    )

    assert build is True
    assert details["base_history_iters"] == 1000
    assert details["base_iters"] == 1000
    assert fake.state["spla_hard_schur_cost_model_base_history_iters"] == 1000
    assert fake.state["spla_hard_schur_cost_model_reason"] == "predicted_speedup"


def test_spla_hard_schur_cache_token_uses_accepted_linearization_not_attempt_iter():
    class ProductCtx:
        device = torch.device("cpu")

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {"iter": 10, "naccept": 3, "spla_linearization_epoch": 7}
            self.total_parameters = 4
            self._last_S_diag = torch.ones(4)

    fake = FakeSPLA()
    token0 = fake._spla_hard_schur_linearization_token(product_ctx=ProductCtx(), n=4)
    fake.state["iter"] = 11
    token1 = fake._spla_hard_schur_linearization_token(product_ctx=ProductCtx(), n=4)
    fake.state["spla_linearization_epoch"] = 8
    token2 = fake._spla_hard_schur_linearization_token(product_ctx=ProductCtx(), n=4)

    assert token1 == token0
    assert token2 != token0


def test_spla_hard_schur_cost_gate_skips_reduced_ritz_setup_before_history():
    h = 2
    c = 40
    selection = HardSchurSelection(
        hard_indices=torch.arange(h, dtype=torch.long),
        complement_indices=torch.arange(h, h + c, dtype=torch.long),
        selected_block_indices=(0,),
        complement_block_indices=tuple(range(1, c + 1)),
        selected_block_ids=("hard",),
        selected_block_scores=(1.0,),
        selected_block_sizes=(h,),
        selector="trace",
        budget=h,
    )

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {"spla_segment_block_exact": True, "spla_base": "segment_block"}
            self.spla_cost_model_enable = True
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_cost_base_iters = 10
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 0.0
            self.spla_hard_schur_ritz_enable = True
            self.spla_hard_schur_ritz_rank_cap = 16
            self.spla_generic_ritz_dense_nmax = 0
            self.spla_generic_ritz_oversample = 8
            self.spla_generic_ritz_krylov_dim = 24
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2

    fake = FakeSPLA()
    build, details = fake._spla_hard_schur_cost_decision(
        n=h + c,
        selection=selection,
        principal_hit=False,
        maxit_eff=10,
        base_precond_available=True,
        validation_probes=0,
    )

    assert build is True
    assert details["ritz_cols_est"] == 24
    assert details["ritz_setup_raw_ms"] > 0.0
    assert details["ritz_setup_ms"] == 0.0
    assert details["ritz_cost_gate_build"] is False
    assert details["ritz_cost_gate_reason"] == "predicted_schur_iters_too_small"
    assert fake.state["spla_hard_schur_cost_model_ritz_setup_ms"] == pytest.approx(details["ritz_setup_ms"])
    assert fake.state["spla_hard_schur_cost_model_ritz_setup_raw_ms"] == pytest.approx(details["ritz_setup_raw_ms"])


def test_spla_hard_schur_cost_gate_accepts_predicted_hard_spectrum():
    dtype = torch.float64
    n = 4
    A = torch.diag(torch.tensor([1.0e-3, 2.0e-3, 1.0, 1.5], dtype=dtype))
    b = torch.tensor([1.0, -0.5, 0.2, -0.1], dtype=dtype)
    damping = torch.zeros(n, dtype=dtype)
    J = torch.diag(torch.sqrt(torch.diagonal(A)))
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="unit_product",
    )
    blocks = (
        SPLAParameterBlock(indices=torch.tensor([0, 1]), identity=("seg", 0), normal=A[:2, :2], chol=torch.linalg.cholesky(A[:2, :2])),
        SPLAParameterBlock(indices=torch.tensor([2, 3]), identity=("seg", 1), normal=A[2:, 2:], chol=torch.linalg.cholesky(A[2:, 2:])),
    )
    principal_calls = 0

    class CountingContext:
        def __getattr__(self, name):
            return getattr(ctx, name)

        def accumulate_principal_normal(self, *args, **kwargs):
            nonlocal principal_calls
            principal_calls += 1
            return ctx.accumulate_principal_normal(*args, **kwargs)

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
                "naccept": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-10
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_model_enable = True
            self.spla_hard_schur_cost_force = False
            self.spla_hard_schur_min_complement_parameters = 0
            self.spla_hard_schur_cost_base_iters = 100
            self.spla_hard_schur_cost_schur_iters = 1
            self.spla_hard_schur_cost_hysteresis = 0.0
            self.spla_hard_schur_cost_assembly_ms = 0.0
            self.spla_hard_route_allow_generic_products = True
            self.spla_cost_CA_ms = 1.0
            self.spla_cost_CB_ms = 0.2
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return CountingContext()

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state.setdefault("controller_decisions_seen", []).append((stage, decision, details))

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=100,
        track=True,
        base_M_inv=lambda X: X,
        provs=[fake.provider],
    )

    assert out is not None
    x, (_its, relres) = out
    assert principal_calls == 1
    assert fake.state["spla_hard_schur_cost_model_build"] is True
    assert fake.state["spla_hard_schur_cost_model_reason"] == "predicted_speedup"
    assert fake.state["spla_hard_schur_used"] is True
    assert float(relres.item()) < 1e-10
    torch.testing.assert_close(x, torch.linalg.solve(A, b), rtol=1e-10, atol=1e-8)
    assert any(
        stage == "hard_schur_cost_model" and decision == "continue"
        for stage, decision, _details in fake.state["controller_decisions_seen"]
    )


def test_spla_hard_schur_fails_closed_on_principal_probe_mismatch():
    dtype = torch.float64
    n = 4
    A_true = torch.diag(torch.tensor([3.0, 4.0, 5.0, 6.0], dtype=dtype))
    J_wrong = torch.diag(torch.tensor([2.0, 2.0, 1.0, 1.0], dtype=dtype))
    b = torch.ones(n, dtype=dtype)
    damping = torch.zeros(n, dtype=dtype)
    lam = 0.0
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J_wrong @ Z,
        apply_jt=lambda Y: J_wrong.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=lam,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="mismatched_product",
    )
    block0 = SPLAParameterBlock(
        indices=torch.tensor([0, 1], dtype=torch.long),
        identity=("seg", 0),
        normal=A_true[:2, :2],
        chol=torch.linalg.cholesky(A_true[:2, :2]),
    )
    block1 = SPLAParameterBlock(
        indices=torch.tensor([2, 3], dtype=torch.long),
        identity=("seg", 1),
        normal=A_true[2:, 2:],
        chol=torch.linalg.cholesky(A_true[2:, 2:]),
    )

    class Provider:
        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": lam,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": (block0, block1),
                "iter": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_budget = 2
            self.spla_hard_schur_selector = "trace"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-12
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_route_allow_generic_products = True
            provider = Provider()
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return ctx

        def _linop_matvec(self, Aop, v):
            return Aop(v)

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A_true @ x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
    )

    assert out is None
    assert fake.state["spla_hard_schur_used"] is False
    assert str(fake.state["spla_hard_schur_fallback_reason"]).startswith("principal_probe_mismatch:")


def test_spla_hard_schur_fails_closed_when_streaming_provider_is_unavailable():
    dtype = torch.float64
    n = 4
    b = torch.ones(n, dtype=dtype)
    H = torch.eye(2, dtype=dtype)
    blocks = (
        SPLAParameterBlock(indices=torch.tensor([0, 1]), identity=("seg", 0), normal=H, chol=torch.linalg.cholesky(H)),
        SPLAParameterBlock(indices=torch.tensor([2, 3]), identity=("seg", 1), normal=H, chol=torch.linalg.cholesky(H)),
    )

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_min_parameters = 0
            self.residual_modules = []

        def _distributed_reduce_enabled(self):
            return False

    fake = FakeSPLA()
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: x,
        b,
        n=n,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[],
    )

    assert out is None
    assert fake.state["spla_hard_schur_fallback_reason"] == "no_residual_modules"


def _hard_schur_collision_descriptor(
    *,
    key: str,
    amplitude_index: int,
    affine_index: int,
    affine_value: float,
    block_key,
    dtype,
) -> AtomicHingeDescriptor:
    return AtomicHingeDescriptor(
        key=("hinge", key),
        channel_key=("channel", 0),
        stage_key=("stage", 0),
        coordinate_key=("x", 0),
        segment_index=0,
        width_index=0,
        parameter_indices=torch.tensor([amplitude_index, affine_index], dtype=torch.long),
        amplitude=torch.tensor(1.0, dtype=dtype),
        affine=torch.tensor([affine_value], dtype=dtype),
        active=True,
        block_key=block_key,
        dtype=dtype,
        device=torch.device("cpu"),
    )


def _make_hard_schur_collision_fake(A: torch.Tensor, b: torch.Tensor, descriptors):
    dtype = A.dtype
    n = int(A.shape[0])
    J = torch.linalg.cholesky(A).mT.contiguous()
    damping = torch.zeros(n, dtype=dtype)
    batch = SPLAWeightedProductBatch(
        n=n,
        row_count=n,
        solve_cols=torch.arange(n),
        col_scale=torch.ones(n, dtype=dtype),
        apply_jz=lambda Z: J @ Z,
        apply_jt=lambda Y: J.mT @ Y,
    )
    ctx = SPLAProductContext(
        n=n,
        dtype=dtype,
        device=torch.device("cpu"),
        lam=0.0,
        damping_diag=damping,
        product_batches=(batch,),
        dense_oracle=False,
        source="collision_fixture",
    )
    blocks = tuple(
        SPLAParameterBlock(
            indices=torch.tensor([i], dtype=torch.long),
            identity=("seg", i),
            normal=A[i : i + 1, i : i + 1].contiguous(),
            chol=torch.linalg.cholesky(A[i : i + 1, i : i + 1]),
        )
        for i in range(n)
    )
    geometry = HingeChannelGeometry(
        channel_key=("channel", 0),
        design_metric=torch.eye(1, dtype=dtype),
    )

    class Provider:
        def num_parameters(self):
            return n

        def jvp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def vjp(self, *_args, **_kwargs):
            return torch.empty(0, dtype=dtype)

        def spla_atomic_hinges(self, _cache, _context):
            return tuple(descriptors), {("channel", 0): geometry}

    class ResidualModule:
        def __init__(self, provider):
            self.providers = [provider]

    class FakeSPLA(SPLAMixin):
        def __init__(self):
            provider = Provider()
            self.state = {
                "lam": 0.0,
                "spla_segment_block_exact": True,
                "_spla_segment_parameter_blocks": blocks,
                "iter": 0,
            }
            self.tiny = 1e-30
            self.vtiny = 1e-30
            self.total_parameters = n
            self.spla_hard_schur_enable = True
            self.spla_hard_schur_min_parameters = 0
            self.spla_hard_schur_budget = 1
            self.spla_hard_schur_selector = "rhs"
            self.spla_hard_schur_validation_probes = 1
            self.spla_hard_schur_validation_tol = 1e-12
            self.spla_hard_schur_true_residual_every = 1
            self.spla_hard_schur_cost_force = True
            self.spla_hard_route_allow_generic_products = True
            self.spla_hard_schur_ritz_enable = False
            self.spla_hard_schur_ritz_rank_cap = 0
            self.spla_generic_ritz_dense_nmax = 0
            self.spla_collision_enable = True
            self.spla_collision_radius = 1e-4
            self.spla_collision_rank_tol = 1e-12
            self.spla_collision_activity_floor = 0.0
            self.spla_collision_amplitude_floor = 1e-12
            self.spla_collision_lower_enable = True
            self.spla_collision_upper_enable = False
            self.spla_collision_opposed_enable = False
            self.spla_collision_exact_duplicate_policy = "mark"
            self.spla_collision_diagnostic_pair_cap = 100
            self.spla_collision_neighbor_chunk_size = 16
            self.spla_collision_neighbor_max_grid_dim = 8
            self.spla_collision_neighbor_max_grid_cells = 128
            self.spla_global_candidate_rank_cap = 8
            self.spla_recycle_enable = True
            self.spla_projected_theta_low = 0.5
            self.spla_projected_theta_high = 1.5
            self.spla_projected_residual_tol = 1e-10
            self.residual_modules = [ResidualModule(provider)]
            self.provider = provider

        def _distributed_reduce_enabled(self):
            return False

        def _spla_streaming_product_context(self, **_kwargs):
            return ctx

        def _linop_matvec(self, Aop, v):
            return Aop(v)

        def _spla_record_coarse_space(self, coarse):
            SPLAMixin._spla_record_coarse_space(self, coarse)
            self.state["recorded_coarse"] = coarse

        def _spla_controller_record_decision(self, stage, decision, **details):
            self.state["controller_decision"] = (stage, decision, details)

    return FakeSPLA()


def test_spla_hard_schur_collision_sidecar_admits_complement_candidate():
    dtype = torch.float64
    A = torch.eye(4, dtype=dtype)
    A[1, 2] = A[2, 1] = 0.9
    b = torch.tensor([10.0, 1.0, -1.0, 0.25], dtype=dtype)
    descriptors = (
        _hard_schur_collision_descriptor(
            key="a",
            amplitude_index=1,
            affine_index=3,
            affine_value=0.0,
            block_key=("left", 0),
            dtype=dtype,
        ),
        _hard_schur_collision_descriptor(
            key="b",
            amplitude_index=2,
            affine_index=3,
            affine_value=1e-8,
            block_key=("right", 0),
            dtype=dtype,
        ),
    )
    fake = _make_hard_schur_collision_fake(A, b, descriptors)
    fake._spla_reset_hard_schur_state()
    out = fake._spla_try_hard_schur_solve(
        lambda x: A @ x,
        b,
        n=4,
        x0=None,
        rtol_true=1e-11,
        atol=0.0,
        minit=0,
        maxit_eff=20,
        track=True,
        base_M_inv=None,
        provs=[fake.provider],
        caches=[None],
    )

    assert out is not None
    x, (_its, relres) = out
    assert fake.state["spla_hard_schur_collision_candidate_rank_reduced"] >= 1
    assert fake.state["spla_hard_schur_collision_admitted_rank"] >= 1
    assert fake.state["spla_hard_schur_collision_selected_rank"] >= 1
    assert fake.state["spla_hard_schur_collision_lifted_rank"] == fake.state["spla_hard_schur_collision_selected_rank"]
    assert fake.state["spla_hard_schur_ritz_rank"] == 0
    assert fake.state["spla_r_used"] == fake.state["spla_hard_schur_collision_selected_rank"]
    assert fake.state["spla_balancing_used"] is True
    assert fake.state["spla_branch"] == "hard_schur_reduced_collision_balancing"
    assert fake.state["recorded_coarse"] is not None
    assert fake.state["_spla_pending_coarse_space"].Z.shape[1] == fake.state["spla_hard_schur_collision_selected_rank"]
    assert float(relres.item()) < 1e-10
    torch.testing.assert_close(x, torch.linalg.solve(A, b), rtol=1e-10, atol=1e-10)


def test_spla_hard_schur_collision_inside_hard_is_dropped():
    dtype = torch.float64
    A = torch.eye(4, dtype=dtype)
    b = torch.tensor([10.0, 9.0, 1.0, 0.5], dtype=dtype)
    descriptors = (
        _hard_schur_collision_descriptor(
            key="a",
            amplitude_index=0,
            affine_index=0,
            affine_value=0.0,
            block_key=("left", 0),
            dtype=dtype,
        ),
        _hard_schur_collision_descriptor(
            key="b",
            amplitude_index=1,
            affine_index=1,
            affine_value=1e-8,
            block_key=("right", 0),
            dtype=dtype,
        ),
    )
    fake = _make_hard_schur_collision_fake(A, b, descriptors)
    fake._spla_reset_hard_schur_state()
    sidecar = fake._spla_build_hard_schur_collision_candidates(
        b,
        n=4,
        provs=[fake.provider],
        caches=[None],
        hard_idx=torch.tensor([0, 1], dtype=torch.long),
        comp_idx=torch.tensor([2, 3], dtype=torch.long),
        rank_cap=8,
    )

    assert sidecar is None
    assert fake.state["spla_hard_schur_collision_dropped_inside_hard"] >= 1
    assert fake.state["spla_hard_schur_collision_reason"] in {
        "all_collision_candidates_inside_hard",
        "all_collision_proposals_inside_hard",
    }


def test_spla_hard_schur_collision_retains_same_complement_block_candidate():
    dtype = torch.float64
    A = torch.eye(4, dtype=dtype)
    b = torch.tensor([10.0, 1.0, -1.0, 0.5], dtype=dtype)
    descriptors = (
        _hard_schur_collision_descriptor(
            key="a",
            amplitude_index=1,
            affine_index=3,
            affine_value=0.0,
            block_key=("same", 0),
            dtype=dtype,
        ),
        _hard_schur_collision_descriptor(
            key="b",
            amplitude_index=2,
            affine_index=3,
            affine_value=1e-8,
            block_key=("same", 0),
            dtype=dtype,
        ),
    )
    fake = _make_hard_schur_collision_fake(A, b, descriptors)
    fake._spla_reset_hard_schur_state()
    sidecar = fake._spla_build_hard_schur_collision_candidates(
        b,
        n=4,
        provs=[fake.provider],
        caches=[None],
        hard_idx=torch.tensor([0], dtype=torch.long),
        comp_idx=torch.tensor([1, 2, 3], dtype=torch.long),
        rank_cap=8,
    )

    assert sidecar is not None
    assert sidecar.Z.shape[0] == 3
    assert sidecar.Z.shape[1] >= 1
    assert fake.state["spla_hard_schur_collision_same_block_suppressed"] == 0
    assert fake.state["spla_hard_schur_collision_reason"] is None
