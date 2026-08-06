# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex contracts for optimizer support code and real-only feature boundaries."""

import pytest
import torch

from nestynet.optimizer.config import LMConfig
from nestynet.optimizer.evidence import EvidenceConfig
from nestynet.optimizer.predictive_lm.constraints import _Constraints
from nestynet.optimizer.predictive_lm.diagnostics import DiagnosticsMixin
from nestynet.optimizer.predictive_lm.lbfgs_escape import LBFGSEscapeMixin
from nestynet.optimizer.predictive_lm.main import Predictive_LM_Optimizer
from nestynet.optimizer.sparse_row_operator import SparseRowOperator


def test_sparse_row_operator_uses_the_hermitian_adjoint():
    operator = SparseRowOperator.from_rows(
        [
            ([0, 2], torch.tensor([1.0 + 2.0j, -0.5j])),
            ([1, 2], torch.tensor([2.0 - 1.0j, 3.0 + 0.25j])),
        ],
        num_cols=3,
        dtype=torch.complex128,
    )
    dense = operator.dense()
    x = torch.tensor([1.0 - 0.5j, 0.25 + 2.0j, -1.5j], dtype=torch.complex128)
    u = torch.tensor([0.75 + 0.5j, -2.0 + 1.0j], dtype=torch.complex128)

    torch.testing.assert_close(operator.matvec(x), dense @ x)
    torch.testing.assert_close(operator.rmatvec(u), dense.mH @ u)
    torch.testing.assert_close(operator.gram_matvec(x), dense.mH @ dense @ x)
    torch.testing.assert_close(operator.gram_dense(), dense.mH @ dense)
    torch.testing.assert_close(
        torch.vdot(operator.matvec(x), u),
        torch.vdot(x, operator.rmatvec(u)),
    )

    # A real cotangent must still produce a complex adjoint result.
    u_real = torch.tensor([1.0, -2.0], dtype=torch.float64)
    adjoint = operator.rmatvec(u_real)
    assert adjoint.dtype == torch.complex128
    torch.testing.assert_close(adjoint, dense.mH @ u_real.to(dense.dtype))
    expected_mean = float(dense.abs().square().sum(dim=0).mean())
    assert operator.mean_gram_diagonal() == pytest.approx(expected_mean)


class _DenseComplexOperator:
    def __init__(self, matrix: torch.Tensor):
        self.matrix = matrix
        self.has_dense = True

    def diag(self):
        # Exercise a backend that retains its complex working dtype here.
        return self.matrix.diagonal()

    def matvec(self, vector):
        return self.matrix @ vector

    def dense(self):
        return self.matrix


class _DiagnosticsHarness(DiagnosticsMixin):
    def __init__(self, dtype: torch.dtype):
        self.params = [torch.nn.Parameter(torch.zeros(3, dtype=dtype))]
        self.state = {"obs_temperature": 0.0}
        self.tiny = 1e-14
        self.parameter_scaling = False
        self.condition_lanczos_iters = 3
        self.condition_kappa1_threshold = 1e3
        self.condition_small_kappa_precision = 3
        self.condition_dense_check = True
        self.condition_dense_cutoff = 32


def test_conditioning_diagnostics_keep_order_statistics_real_for_complex_operators():
    matrix = torch.tensor(
        [
            [3.0, 0.5 + 0.25j, 0.0],
            [0.5 - 0.25j, 2.0, -0.2j],
            [0.0, 0.2j, 1.5],
        ],
        dtype=torch.complex128,
    )
    parts = []
    _DiagnosticsHarness(matrix.dtype)._append_conditioning_operator_parts(
        parts,
        _DenseComplexOperator(matrix),
        lam=0.1,
    )

    assert any(part.startswith("κdiagJ≈") for part in parts)
    assert any(part.startswith("condJ≈") for part in parts)
    assert any(part.startswith("condA≈") for part in parts)


class _ProjectionHarness(LBFGSEscapeMixin):
    def __init__(self, constraints: _Constraints):
        self.constraints = constraints
        self.vtiny = 1e-16


@pytest.mark.parametrize(
    "constraints, message",
    [
        (
            _Constraints(lower=torch.full((2,), -1.0), upper=torch.full((2,), 1.0)),
            "Box constraints require real-valued parameters",
        ),
        (
            _Constraints(C_ineq=torch.eye(2), d_ineq=torch.ones(2)),
            "Inequality constraints require real-valued parameters",
        ),
    ],
)
def test_lbfgs_projection_rejects_manually_injected_order_constraints(constraints, message):
    candidate = torch.zeros(2, dtype=torch.complex128)
    with pytest.raises(TypeError, match=message):
        _ProjectionHarness(constraints)._lbfgs_project_candidate(candidate)


def test_evidence_mode_rejects_complex_parameters_before_building_modules():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.complex128))

    with pytest.raises(TypeError, match="Evidence mode currently requires real-valued"):
        Predictive_LM_Optimizer(
            [parameter],
            [lambda _optimizer: pytest.fail("factory must not run")],
            cfg=LMConfig(),
            evidence_cfg=EvidenceConfig(enabled=True),
        )
