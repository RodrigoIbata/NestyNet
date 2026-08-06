# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex Hermitian contracts for dogleg and Steihaug trust regions."""

from __future__ import annotations

import math

import pytest
import torch

from nestynet.optimizer.gauss_newton_ops import DenseJTJ
from nestynet.optimizer.predictive_lm.core import LMCoreMixin


def _inner(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.vdot(left, right).real.item())


class _DoglegHarness(LMCoreMixin):
    def __init__(self, matrix: torch.Tensor, *, variant: str = "steihaug"):
        self.matrix = matrix
        self.tiny = 1e-12
        self.vtiny = 1e-30
        self.dogleg_variant = variant
        self.dogleg_max_cg_iters = 20
        self.dogleg_rtol = 1e-13

    def _pcg(self, b, **_kwargs):
        return torch.linalg.solve(self.matrix, b), None


def test_complex_cauchy_step_hits_boundary_along_negative_gradient():
    matrix = torch.diag(torch.tensor([2.0, 5.0], dtype=torch.complex128))
    gradient = torch.tensor([1.0 + 2.0j, -0.5 + 0.75j], dtype=torch.complex128)
    delta = 0.05
    harness = _DoglegHarness(matrix)

    actual = harness._dogleg_step(DenseJTJ(matrix), gradient, delta, None)

    expected = -(delta / math.sqrt(_inner(gradient, gradient))) * gradient
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)
    assert math.sqrt(_inner(actual, actual)) == pytest.approx(delta, abs=1e-13)


def test_complex_steihaug_interior_step_matches_dense_newton_solve():
    matrix = torch.diag(torch.tensor([1.5, 4.0, 7.0], dtype=torch.complex128))
    gradient = torch.tensor(
        [1.0 + 0.5j, -0.25 + 1.5j, 0.75 - 0.4j],
        dtype=torch.complex128,
    )
    harness = _DoglegHarness(matrix)

    actual = harness._dogleg_step(DenseJTJ(matrix), gradient, 10.0, None)

    torch.testing.assert_close(actual, -torch.linalg.solve(matrix, gradient), atol=2e-13, rtol=2e-13)


def test_complex_scaled_steihaug_step_returns_unscaled_dense_solution():
    matrix = torch.diag(torch.tensor([2.0, 5.0, 9.0], dtype=torch.complex128))
    gradient = torch.tensor(
        [0.5 + 1.0j, -1.25 + 0.25j, 0.4 - 0.8j],
        dtype=torch.complex128,
    )
    scaling = torch.tensor([0.5, 2.0, 1.5], dtype=torch.float64)
    harness = _DoglegHarness(matrix)

    actual = harness._dogleg_step(DenseJTJ(matrix), gradient, 10.0, scaling)

    torch.testing.assert_close(actual, -torch.linalg.solve(matrix, gradient), atol=2e-13, rtol=2e-13)


def test_complex_steihaug_boundary_step_uses_real_hermitian_root():
    matrix = torch.diag(torch.tensor([1.0, 100.0], dtype=torch.complex128))
    gradient = torch.tensor([1.0 + 1.0j, 1.0 - 2.0j], dtype=torch.complex128)
    delta = 0.3
    harness = _DoglegHarness(matrix)

    actual = harness._dogleg_step(DenseJTJ(matrix), gradient, delta, None)

    direction = -torch.linalg.solve(matrix, gradient)
    expected = (delta / math.sqrt(_inner(direction, direction))) * direction
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)
    assert math.sqrt(_inner(actual, actual)) == pytest.approx(delta, abs=2e-13)


def test_complex_steihaug_negative_curvature_moves_to_boundary():
    matrix = torch.tensor(
        [[1.0, 11.0], [11.0, 100.0]],
        dtype=torch.complex128,
    )
    phase = torch.tensor(1.0 + 1.0j, dtype=torch.complex128)
    gradient = torch.tensor([-0.1, 1.0], dtype=torch.complex128) * phase
    delta = 0.2
    harness = _DoglegHarness(matrix)

    actual = harness._dogleg_step(DenseJTJ(matrix), gradient, delta, None)

    preconditioned_direction = -gradient / matrix.diagonal().real
    assert _inner(preconditioned_direction, matrix @ preconditioned_direction) < 0.0
    expected = (
        delta / math.sqrt(_inner(preconditioned_direction, preconditioned_direction))
    ) * preconditioned_direction
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)
    assert math.sqrt(_inner(actual, actual)) == pytest.approx(delta, abs=2e-13)


def test_complex_powell_boundary_intersection_matches_manual_oracle():
    matrix = torch.diag(torch.tensor([1.0, 100.0], dtype=torch.complex128))
    gradient = torch.tensor([1.0 + 1.0j, 1.0 - 2.0j], dtype=torch.complex128)
    delta = 0.3
    harness = _DoglegHarness(matrix, variant="powell")

    actual = harness._dogleg_step(DenseJTJ(matrix), gradient, delta, None)

    gradient2 = _inner(gradient, gradient)
    steepest = -(gradient2 / _inner(gradient, matrix @ gradient)) * gradient
    newton = -torch.linalg.solve(matrix, gradient)
    direction = newton - steepest
    cross = _inner(steepest, direction)
    direction2 = _inner(direction, direction)
    discriminant = cross * cross + direction2 * (delta * delta - _inner(steepest, steepest))
    tau = (-cross + math.sqrt(max(discriminant, 0.0))) / direction2
    expected = steepest + tau * direction
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)
    assert math.sqrt(_inner(actual, actual)) == pytest.approx(delta, abs=2e-13)


def test_complex_try_dogleg_executes_and_reports_dense_model_ratio():
    class _Constraints:
        @staticmethod
        def has_eq() -> bool:
            return False

    class _TryHarness(_DoglegHarness):
        def __init__(self, target: torch.Tensor):
            matrix = torch.eye(target.numel(), dtype=target.dtype)
            super().__init__(matrix)
            self.use_dogleg_hybrid = True
            self.state = {"is_anneal": False, "last_g_pure": -target}
            self.constraints = _Constraints()
            self._A_ops_global = [DenseJTJ(matrix)]
            self.parameter_scaling = False
            self.residual_modules = ()
            self.target = target

        def _accum_f_sq_cached(self, _modules, parameters, **_kwargs):
            residual = parameters - self.target
            return torch.vdot(residual, residual).real

    target = torch.tensor([0.5 + 0.75j, -1.0 + 0.25j], dtype=torch.complex128)
    parameters = torch.zeros_like(target)
    f_sq = torch.vdot(target, target).real
    harness = _TryHarness(target)

    accepted, proposal, f_try, rho = harness._try_dogleg(parameters, target, f_sq)

    assert accepted is True
    torch.testing.assert_close(proposal, target, atol=2e-13, rtol=2e-13)
    assert float(f_try.item()) < 1e-24
    assert rho == pytest.approx(1.0, abs=2e-13)
