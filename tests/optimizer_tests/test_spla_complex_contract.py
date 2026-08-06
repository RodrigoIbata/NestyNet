# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex/Hermitian contracts for SPLA exact and coarse-space algebra."""

from __future__ import annotations

import torch

from nestynet.optimizer import registry
from nestynet.optimizer.predictive_lm.spla import SPLAMixin


class _DenseMetric:
    def __init__(self, matrix: torch.Tensor):
        self.matrix = matrix
        self.device = matrix.device
        self.dtype = matrix.dtype

    def matvec(self, value: torch.Tensor) -> torch.Tensor:
        return self.matrix @ value

    def solve(self, value: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(self.matrix, value)


class _ComplexDummy(SPLAMixin):
    def __init__(self):
        self.state = {}
        self.tiny = 1e-12
        self.vtiny = 1e-30
        self.spla_enable = True
        self.spla_collision_rank_tol = 1e-13
        self.spla_generic_ritz_harmonic_enable = False


class _ZeroProjectedSolveDummy(_ComplexDummy):
    """Expose only the exact coarse correction in legacy deflation tests."""

    def _pcg_solve(self, b, *, track=False, **_kwargs):
        x = torch.zeros_like(b)
        if track:
            return x, (torch.tensor(0), torch.linalg.vector_norm(b))
        return x


class _ExtraColumnsOnlyDummy(_ComplexDummy):
    def _spla_build_gate_graph_basis(self, **_kwargs):
        return None

    def _spla_build_residual_krylov(self, *_args, **_kwargs):
        return None


def _complex_normal(size: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn(size, size, dtype=torch.complex128, generator=generator)
    return raw.mH @ raw + 0.75 * torch.eye(size, dtype=raw.dtype)


def test_complex_column_cg_matches_dense_hermitian_solve():
    torch.manual_seed(101)
    matrix = _complex_normal(7, seed=101)
    rhs = torch.randn(7, 3, dtype=torch.complex128)
    opt = _ComplexDummy()

    actual = opt._spla_cg_solve_columns(
        lambda value: matrix @ value,
        rhs,
        M_inv=lambda value: value,
        maxit=30,
        rtol=1e-13,
    )

    assert actual is not None
    torch.testing.assert_close(actual, torch.linalg.solve(matrix, rhs), atol=2e-11, rtol=2e-11)


def test_complex_exact_metric_ritz_modes_match_dense_generalized_oracle():
    torch.manual_seed(102)
    n = 6
    metric_matrix = _complex_normal(n, seed=102)
    operator = _complex_normal(n, seed=103)
    metric = _DenseMetric(metric_matrix)
    trial = torch.randn(n, n, dtype=torch.complex128)
    opt = _ComplexDummy()

    orthonormal = opt._spla_B_orthonormalize(metric, trial)
    assert orthonormal is not None
    torch.testing.assert_close(
        orthonormal.mH @ metric_matrix @ orthonormal,
        torch.eye(n, dtype=trial.dtype),
        atol=2e-11,
        rtol=2e-11,
    )

    modes, metadata = opt._spla_extract_exact_metric_ritz_modes(
        lambda value: operator @ value,
        metric,
        trial,
        rank_cap=2,
        oversample=0,
        reason="complex_dense_oracle",
    )

    assert modes is not None
    assert modes.shape == (n, 4)
    assert len(metadata) == 4
    chol = torch.linalg.cholesky(metric_matrix)
    left = torch.linalg.solve_triangular(chol, operator, upper=False)
    whitened = torch.linalg.solve_triangular(chol, left.mH, upper=False).mH
    oracle = torch.linalg.eigvalsh(0.5 * (whitened + whitened.mH))
    expected = torch.cat((oracle[:2], oracle.flip(0)[:2]))
    reported = torch.tensor(
        [entry["projected_theta"] for entry in metadata],
        dtype=oracle.dtype,
    )
    torch.testing.assert_close(reported, expected, atol=2e-10, rtol=2e-10)

    for column, entry in zip(modes.mT, metadata):
        quotient = torch.vdot(column, operator @ column) / torch.vdot(
            column,
            metric_matrix @ column,
        )
        assert abs(float(quotient.imag)) < 2e-11
        assert abs(float(quotient.real) - float(entry["projected_theta"])) < 2e-10


def test_complex_legacy_deflation_uses_hermitian_coarse_projection():
    torch.manual_seed(104)
    n, rank = 7, 3
    unitary, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.complex128))
    basis = unitary[:, :rank]
    spectrum = torch.linspace(0.8, 3.2, n, dtype=torch.float64).to(torch.complex128)
    operator = unitary @ torch.diag(spectrum) @ unitary.mH
    rhs = basis @ torch.randn(rank, dtype=torch.complex128)
    expected = torch.linalg.solve(operator, rhs)
    opt = _ZeroProjectedSolveDummy()

    actual = opt._deflated_cg_solve(
        lambda value: operator @ value,
        rhs,
        basis,
        None,
        rtol=1e-12,
        maxit=5,
    )

    torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)


def test_complex_legacy_U_deflation_uses_hermitian_coarse_projection():
    torch.manual_seed(105)
    n, rank = 8, 2
    unitary, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.complex128))
    basis = unitary[:, :rank]
    spectrum = torch.linspace(1.0, 4.0, n, dtype=torch.float64).to(torch.complex128)
    operator = unitary @ torch.diag(spectrum) @ unitary.mH
    rhs = basis @ torch.randn(rank, dtype=torch.complex128)
    opt = _ZeroProjectedSolveDummy()

    actual = opt._spla_deflated_from_U(
        lambda value: operator @ value,
        rhs,
        basis,
        None,
        n,
        None,
        1e-12,
        5,
        1,
        False,
        False,
    )

    torch.testing.assert_close(actual, torch.linalg.solve(operator, rhs), atol=2e-11, rtol=2e-11)


def test_complex_coarse_energy_pruning_uses_squared_magnitude():
    opt = _ExtraColumnsOnlyDummy()
    opt.spla_coarse_rank_cap = 1
    opt.spla_coarse_rank = 1
    opt.spla_rank = 1
    opt.spla_rmin = 1
    opt.spla_prune_metric = "Dinv"
    opt.spla_coarse_rank_tol = 1e-12
    opt.state["_diag_Dlm"] = torch.ones(2)
    columns = torch.tensor(
        [[1.0 + 1.0j, 0.0], [0.0, 1.0]],
        dtype=torch.complex128,
    )
    operator = torch.diag(torch.tensor([1.0, 100.0], dtype=torch.complex128))

    coarse = opt._spla_build_high_rho_coarse_space(
        lambda value: operator @ value,
        torch.ones(2, dtype=torch.complex128),
        None,
        force=True,
        extra_cols=columns,
        reason="complex_energy",
    )

    assert coarse is not None
    assert coarse.Z.shape == (2, 1)
    assert float(coarse.Z[0, 0].abs().item()) > 1.0 - 1e-12
    assert float(coarse.Z[1, 0].abs().item()) < 1e-12


class _ComplexMixtureProvider:
    def __init__(self, jacobian: torch.Tensor, row_weights: torch.Tensor):
        self._jacobian = jacobian
        self._row_weights = row_weights

    def jacobian(self, _cache, out_dim=None):
        assert out_dim is None
        return self._jacobian

    def num_parameters(self) -> int:
        return int(self._jacobian.shape[-1])

    def _row_weights_from_cache(self, _cache):
        return self._row_weights


def test_complex_mixture_blocks_match_weighted_hermitian_grams():
    torch.manual_seed(106)
    batch, segments, width = 9, 2, 3
    n = segments * width
    jacobian = torch.randn(batch, 1, n, dtype=torch.complex128)
    row_weights = torch.linspace(0.4, 1.6, batch, dtype=torch.float64).unsqueeze(1)
    provider = _ComplexMixtureProvider(jacobian, row_weights)
    cache = {
        "alpha": torch.full((segments,), 1.0 / segments),
        "G": torch.ones(batch, segments),
        "f": torch.ones(batch, 1),
        "S": segments,
        "Pseg": width,
    }
    opt = _ComplexDummy()
    opt.provider_offsets = registry.new_offsets()
    opt.state["_spla_diag_base"] = torch.ones(n)
    opt.state["lam"] = 0.0

    preconditioner = opt._spla_build_mixture_component_block_precond(
        lambda value: value,
        n,
        jacobian.dtype,
        jacobian.device,
        [provider],
        [cache],
        [1.0],
    )

    assert preconditioner is not None
    blocks = opt.state["_spla_component_parameter_blocks"]
    assert len(blocks) == segments
    for segment, block in enumerate(blocks):
        local = jacobian[:, 0, segment * width : (segment + 1) * width]
        oracle = local.mH @ (row_weights.to(local.dtype) * local) / batch
        oracle = oracle + opt.tiny * torch.eye(width, dtype=local.dtype)
        torch.testing.assert_close(block.normal, oracle, atol=2e-11, rtol=2e-11)

    rhs = torch.randn(n, 2, dtype=torch.complex128)
    expected = torch.empty_like(rhs)
    for block in blocks:
        expected.index_copy_(
            0,
            block.indices,
            torch.linalg.solve(block.normal, rhs.index_select(0, block.indices)),
        )
    torch.testing.assert_close(preconditioner.matvec(rhs), expected, atol=2e-11, rtol=2e-11)
