# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex-algebra contracts for equality-constrained LM systems."""

from contextlib import contextmanager

import pytest
import torch

from nestynet.optimizer.gauss_newton_ops import DenseJTJ
from nestynet.optimizer.predictive_lm.constraints import ConstraintsMixin, _Constraints


class _ConstraintHarness(ConstraintsMixin):
    def __init__(self, solve_matrix: torch.Tensor):
        self.solve_matrix = solve_matrix
        self.params = [
            torch.nn.Parameter(
                torch.zeros(solve_matrix.shape[0], dtype=solve_matrix.dtype)
            )
        ]
        self.total_parameters = int(solve_matrix.shape[0])
        self.device = solve_matrix.device
        self.constraints = _Constraints()
        self.parameter_scaling = False
        self.nystrom_enable = False
        self.lambda_scheme = "dennis_more"
        self.use_rho_with_marquardt = False
        self.tiny = 1e-14
        self.state = {}

    @contextmanager
    def _spla_off(self):
        yield

    def _pcg(self, rhs, **_kwargs):
        solution = torch.linalg.solve(self.solve_matrix, rhs)
        return solution, (1, 0.0)


def test_complex_range_space_step_matches_dense_kkt_oracle():
    torch.manual_seed(840)
    size = 6
    constraints = 2
    raw = torch.randn(size, size, dtype=torch.complex128)
    normal = raw.mH @ raw + 1.5 * torch.eye(size, dtype=torch.complex128)
    damping = 0.3
    damping_diag = torch.linspace(0.8, 1.4, size, dtype=torch.float64)
    damped = normal + damping * torch.diag(damping_diag).to(normal)
    gradient = torch.randn(size, dtype=torch.complex128)
    matrix = torch.randn(constraints, size, dtype=torch.complex128)
    base = torch.randn(size, dtype=torch.complex128)
    target = torch.randn(constraints, dtype=torch.complex128)

    harness = _ConstraintHarness(damped)
    harness.set_linear_constraints(matrix, target)
    step, iterations, prediction = harness._lm_linear_step_eq_range_space(
        Aop_unscaled=DenseJTJ(normal),
        Aop_scaled=DenseJTJ(normal),
        g_scaled=gradient,
        lam=damping,
        D_lm=damping_diag,
        S_diag=None,
        x_prev=None,
        tiny=harness.tiny,
        have_dense=True,
        p_base=base,
    )

    residual = target - matrix @ base
    kkt = normal.new_zeros(size + constraints, size + constraints)
    kkt[:size, :size] = damped
    kkt[:size, size:] = matrix.mH
    kkt[size:, :size] = matrix
    rhs = torch.cat((-gradient, residual))
    expected = torch.linalg.solve(kkt, rhs)[:size]
    expected_prediction = (
        -torch.vdot(gradient, expected)
        - 0.5 * torch.vdot(expected, normal @ expected)
    ).real

    assert iterations == constraints + 1
    torch.testing.assert_close(step, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(matrix @ (base + step), target, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(prediction, expected_prediction, atol=1e-10, rtol=1e-10)


def test_order_constraints_reject_complex_parameter_spaces_explicitly():
    harness = _ConstraintHarness(torch.eye(3, dtype=torch.complex128))

    with pytest.raises(TypeError, match="Box constraints require real-valued"):
        harness.set_box_constraints(lower=-1.0, upper=1.0)
    with pytest.raises(TypeError, match="Inequality constraints require real-valued"):
        harness.set_inequality_constraints(torch.eye(3), torch.ones(3))
