# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Operator-interface contracts for the canonical SPLA balancing inverse."""

import torch

from nestynet.optimizer.predictive_lm.spla_preconditioners import (
    FixedBalancingPreconditioner,
    build_fixed_balancing_preconditioner,
)


class _VectorOnlyOperator:
    def __init__(self, matrix: torch.Tensor):
        self.matrix = matrix

    def matvec(self, vector: torch.Tensor) -> torch.Tensor:
        assert vector.ndim == 1
        return self.matrix @ vector


def test_balancing_builder_accepts_vector_only_normal_operators():
    torch.manual_seed(41)
    raw = torch.randn(6, 6, dtype=torch.complex128)
    normal = raw.mH @ raw + torch.eye(6, dtype=torch.complex128)
    basis, _ = torch.linalg.qr(torch.randn(6, 2, dtype=torch.complex128))

    preconditioner = build_fixed_balancing_preconditioner(
        None,
        _VectorOnlyOperator(normal),
        basis,
    )

    torch.testing.assert_close(preconditioner.AZ, normal @ basis)
    torch.testing.assert_close(
        preconditioner.matvec(normal @ basis),
        basis,
        atol=1e-11,
        rtol=1e-11,
    )


def test_balancing_preconditioner_batches_a_vector_only_base_operator():
    torch.manual_seed(42)
    n, rank = 7, 2
    raw = torch.randn(n, n, dtype=torch.float64)
    normal = raw.mT @ raw + torch.eye(n, dtype=torch.float64)
    basis, _ = torch.linalg.qr(torch.randn(n, rank, dtype=torch.float64))
    AZ = normal @ basis
    coarse = 0.5 * (basis.mT @ AZ + AZ.mT @ basis)
    chol = torch.linalg.cholesky(coarse)
    diagonal = torch.linspace(0.5, 1.5, n)
    base = _VectorOnlyOperator(torch.diag(diagonal))
    preconditioner = FixedBalancingPreconditioner(base, basis, AZ, chol)
    rhs = torch.randn(n, 3)

    def solve_coarse(value):
        return torch.cholesky_solve(value, chol)

    coefficients = solve_coarse(basis.mT @ rhs)
    projected = rhs - AZ @ coefficients
    base_applied = diagonal[:, None] * projected
    expected = (
        base_applied
        - basis @ solve_coarse(AZ.mT @ base_applied)
        + basis @ coefficients
    )

    torch.testing.assert_close(preconditioner.matvec(rhs), expected)
