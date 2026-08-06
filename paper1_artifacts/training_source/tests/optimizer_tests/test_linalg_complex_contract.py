# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Complex-Hermitian contracts for LM linear-algebra helpers."""

from types import SimpleNamespace

import torch

import nestynet.optimizer.predictive_lm.linalg as linalg_module
from nestynet.optimizer.gauss_newton_ops import DenseJTJ
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin


def _complex_hpd(n: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(n + 3, n, dtype=torch.float64, generator=generator)
    imag = torch.randn(n + 3, n, dtype=torch.float64, generator=generator)
    raw = torch.complex(real, imag)
    shift = torch.linspace(0.5, 1.5, n, dtype=torch.float64).to(raw.dtype)
    matrix = raw.mH @ raw + torch.diag(shift)
    return 0.5 * (matrix + matrix.mH)


def _complex_vector(n: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(n, dtype=torch.float64, generator=generator)
    imag = torch.randn(n, dtype=torch.float64, generator=generator)
    return torch.complex(real, imag)


def _complex_unitary(n: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(n, n, dtype=torch.float64, generator=generator)
    imag = torch.randn(n, n, dtype=torch.float64, generator=generator)
    basis, _ = torch.linalg.qr(torch.complex(real, imag))
    return basis


class _DirectPredictorHarness(LinearAlgebraMixin):
    def __init__(self):
        self.state = {"iter": 0, "lam_over_medJ_alg": 1.0}
        self.tiny = 1e-14
        self.vtiny = 1e-30
        self.direct_predictor_enable = True
        self.direct_predictor_min_n = 0
        self.direct_predictor_tau_c = 0.75
        self.direct_predictor_validation = "both"
        self.direct_predictor_tau_eff = 0.5
        self.direct_predictor_use_U = "never"
        self.direct_predictor_u_source = "spla"
        self.direct_predictor_base_scale = 1.0
        self.direct_predictor_base_scale_auto = False
        self.direct_predictor_rank_policy = "fixed"


class _LocalSubspaceHarness(LinearAlgebraMixin):
    def __init__(self, basis: torch.Tensor, exact_matrix: torch.Tensor | None = None):
        self.state = {"iter": 1, "lam_over_medJ_alg": 1.0e12}
        self.device = basis.device
        self.total_parameters = int(basis.shape[0])
        self.tiny = 1e-14
        self.vtiny = 1e-30
        self.local_manifold_enable = True
        self.local_manifold_warmup_iters = 0
        self.lm_subspace_min_n = 0
        self.lm_subspace_tau_c = 1.0
        self.lm_subspace_include_grad = True
        self.exact_curvature_enable = exact_matrix is not None
        self.exact_curvature_apply_correction = exact_matrix is not None
        self.exact_curvature_shift_rel = 0.0
        self.exact_curvature_eig_floor_rel = 0.0
        self._basis = basis
        self._exact_matrix = exact_matrix

    @staticmethod
    def _linop_matmat(operator, matrix):
        return operator.matmat(matrix)

    def _build_local_subspace_basis(self, **_kwargs):
        ncols = int(self._basis.shape[1])
        heuristic_rank = ncols if self._exact_matrix is None else max(1, ncols // 2)
        return self._basis, {
            "amap_union": torch.arange(self.total_parameters, device=self.device),
            "basis_source": "heuristic" if self._exact_matrix is None else "exact_augmented",
            "heuristic_rank": heuristic_rank,
            "response_rank": ncols - heuristic_rank,
            "probe_cols": 0,
            "krand": 0,
            "kprev": 0,
            "ksec": 0,
            "use_secant_global": False,
            "U": None,
        }

    def _assemble_local_exact_for_basis(self, *, Z, **_kwargs):
        if self._exact_matrix is None:
            return None, {"used": False, "reason": "test_disabled"}
        return self._exact_matrix @ Z, {"used": True, "reason": "dense_test_oracle"}


def test_complex_block_cholesky_preconditioner_uses_the_adjoint_factor():
    torch.manual_seed(51)
    raw = torch.randn(4, 4, dtype=torch.complex128)
    normal = raw.mH @ raw + torch.eye(4, dtype=torch.complex128)
    damping = 0.15

    class Harness(LinearAlgebraMixin):
        enable_block_precond = True
        precond_when = "always"
        precond_blocks_min = 1
        precond_block_dense_cutoff = 16
        precond_mem_frac = 1.0
        constraints = SimpleNamespace(has_eq=lambda: False)
        state = {}

    optimizer = Harness()
    indices = torch.arange(4)
    optimizer._blocks_current = [(DenseJTJ(normal), indices)]
    preconditioner = optimizer._try_block_precond(
        S_diag=None,
        lam=damping,
        D_lm=torch.ones(4),
        diag_A=normal.diagonal().real + damping,
        n=4,
    )
    rhs = torch.randn(4, 3, dtype=torch.complex128)
    expected = torch.linalg.solve(
        normal + damping * torch.eye(4, dtype=torch.complex128),
        rhs,
    )

    assert preconditioner is not None
    torch.testing.assert_close(preconditioner(rhs), expected)


def test_direct_predictor_matches_complex_diagonal_dense_oracle():
    diagonal = torch.tensor([1.5, 2.0, 3.5, 5.0], dtype=torch.float64)
    normal = torch.diag(diagonal).to(torch.complex128)
    gradient = _complex_vector(4, seed=101)
    damping = torch.linspace(0.4, 1.0, 4, dtype=torch.float64)
    lam = 0.3
    operator = DenseJTJ(normal)

    result = _DirectPredictorHarness()._try_direct_predictor(
        Aop_unscaled=operator,
        Aop_scaled=operator,
        g_scaled=gradient,
        g_unscaled=gradient,
        S_diag=None,
        D_lm=damping,
        lam=lam,
        diag_A=diagonal + lam * damping,
        schur_base=None,
    )

    assert result is not None
    step, iterations, predicted, _full = result
    expected = torch.linalg.solve(normal + lam * torch.diag(damping).to(normal.dtype), -gradient)
    expected_predicted = (
        -torch.vdot(gradient, expected)
        - 0.5 * torch.vdot(expected, normal @ expected)
    ).real
    torch.testing.assert_close(step, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(predicted, expected_predicted, rtol=1e-12, atol=1e-12)
    assert predicted.dtype == torch.float64
    assert iterations == 0


def test_complex_exact_response_projection_uses_hermitian_orthogonal_complement(monkeypatch):
    n = 4
    gradient = _complex_vector(n, seed=201)
    response = _complex_vector(n, seed=202).view(-1, 1)

    class _BasisHarness(LinearAlgebraMixin):
        def __init__(self):
            self.state = {"iter": 0}
            self.device = gradient.device
            self.total_parameters = n
            self.tiny = 1e-14
            self.vtiny = 1e-30
            self.lm_subspace_use_secant_global = False
            self.lm_subspace_use_secant_top = 0
            self.lm_subspace_include_grad = True
            self.lm_subspace_use_U = "never"
            self.lm_subspace_random_cols = 0
            self.lm_subspace_use_prev = 0
            self.lm_subspace_rank = 2
            self.exact_curvature_probe_cols = 1

        def _exact_curvature_ready_for_local_subspace(self, **_kwargs):
            return True

    monkeypatch.setattr(
        linalg_module,
        "_assemble_reduced_exact_correction_columns",
        lambda *_args, **_kwargs: (response, {"used": True, "reason": "test_oracle"}),
    )
    basis, metadata = _BasisHarness()._build_local_subspace_basis(
        g_scaled=gradient,
        S_diag=None,
    )

    gradient_direction = (gradient / torch.linalg.vector_norm(gradient)).view(-1, 1)
    response_perp = response - gradient_direction @ (gradient_direction.mH @ response)
    expected_blind_fraction = torch.linalg.vector_norm(response_perp) / torch.linalg.vector_norm(response)
    assert basis is not None
    torch.testing.assert_close(
        torch.as_tensor(metadata["beta_blind"]),
        expected_blind_fraction,
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(basis.mH @ basis, torch.eye(2, dtype=basis.dtype), rtol=1e-12, atol=1e-12)
    assert metadata["basis_source"] == "exact_augmented"


def test_local_subspace_complex_full_basis_matches_dense_oracle():
    n = 5
    normal = _complex_hpd(n, seed=301)
    gradient = _complex_vector(n, seed=302)
    basis = _complex_unitary(n, seed=303)
    damping = torch.linspace(0.6, 1.4, n, dtype=torch.float64)
    lam = 0.2
    operator = DenseJTJ(normal)

    result = _LocalSubspaceHarness(basis)._try_local_subspace_solve(
        Aop_unscaled=operator,
        Aop_scaled=operator,
        g_scaled=gradient,
        g_unscaled=gradient,
        S_diag=None,
        D_lm=damping,
        lam=lam,
        schur_base=None,
    )

    assert result is not None
    step, iterations, predicted, _full = result
    expected = torch.linalg.solve(normal + lam * torch.diag(damping).to(normal.dtype), -gradient)
    expected_predicted = (
        -torch.vdot(gradient, expected)
        - 0.5 * torch.vdot(expected, normal @ expected)
    ).real
    torch.testing.assert_close(step, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(predicted, expected_predicted, rtol=1e-11, atol=1e-11)
    assert predicted.dtype == torch.float64
    assert iterations == 0


def test_local_subspace_complex_exact_correction_matches_dense_oracle():
    n = 6
    normal = _complex_hpd(n, seed=401)
    basis = _complex_unitary(n, seed=402)
    gradient = _complex_vector(n, seed=403)
    raw_correction = _complex_hpd(n, seed=404)
    correction = 0.05 * raw_correction / torch.linalg.matrix_norm(raw_correction)
    damping = torch.linspace(0.5, 1.0, n, dtype=torch.float64)
    lam = 0.15
    operator = DenseJTJ(normal)
    optimizer = _LocalSubspaceHarness(basis, correction)

    result = optimizer._try_local_subspace_solve(
        Aop_unscaled=operator,
        Aop_scaled=operator,
        g_scaled=gradient,
        g_unscaled=gradient,
        S_diag=None,
        D_lm=damping,
        lam=lam,
        schur_base=None,
    )

    assert result is not None
    step, _iterations, predicted, _full = result
    dense_exact = normal + correction + lam * torch.diag(damping).to(normal.dtype)
    expected = torch.linalg.solve(dense_exact, -gradient)
    expected_predicted = (
        -torch.vdot(gradient, expected)
        - 0.5 * torch.vdot(expected, normal @ expected)
        - 0.5 * torch.vdot(expected, correction @ expected)
    ).real
    heuristic_rank = n // 2
    expected_cross = basis[:, :heuristic_rank].mH @ (correction @ basis)[:, heuristic_rank:]
    expected_eta_cross = torch.linalg.matrix_norm(expected_cross) / torch.linalg.matrix_norm(basis.mH @ normal @ basis)

    torch.testing.assert_close(step, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(predicted, expected_predicted, rtol=1e-11, atol=1e-11)
    assert optimizer.state["local_subspace_exact_correction_used"] is True
    torch.testing.assert_close(
        torch.as_tensor(optimizer.state["local_subspace_exact_correction_eta_cross"]),
        expected_eta_cross,
        rtol=1e-11,
        atol=1e-11,
    )
