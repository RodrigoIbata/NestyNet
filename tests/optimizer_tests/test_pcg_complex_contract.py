# SPDX-License-Identifier: MPL-2.0

import torch

import nestynet.optimizer.predictive_lm.linalg as linalg_module
from nestynet.optimizer.gauss_newton_ops import DenseJTJ, SchurJTJ
from nestynet.optimizer.predictive_lm.hard_schur import solve_hard_schur_system
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin


class _PythonPCG(LinearAlgebraMixin):
    def __init__(self, *, use_cpp: bool = False):
        self.state = {}
        self.spla_enable = False
        self.spla_recycle_k = 0
        self.use_cpp_pcg = use_cpp


def _complex_hpd(n: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(n + 3, n, dtype=torch.float64, generator=generator)
    imag = torch.randn(n + 3, n, dtype=torch.float64, generator=generator)
    raw = torch.complex(real, imag)
    shift = torch.linspace(0.4, 1.6, n, dtype=torch.float64).to(raw.dtype)
    matrix = raw.mH @ raw + torch.diag(shift)
    return 0.5 * (matrix + matrix.mH)


def _complex_vector(n: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(n, dtype=torch.float64, generator=generator)
    imag = torch.randn(n, dtype=torch.float64, generator=generator)
    return torch.complex(real, imag)


def test_python_pcg_matches_complex_hermitian_dense_oracle_and_bypasses_cpp(monkeypatch):
    n = 9
    matrix = _complex_hpd(n, seed=101)
    rhs = _complex_vector(n, seed=102)

    def _forbidden_cpp_resolution():
        raise AssertionError("complex systems must not load the real-only C++ PCG")

    monkeypatch.setattr(linalg_module, "_resolve_cpp_solver", _forbidden_cpp_resolution)

    solution, (iterations, residual) = _PythonPCG(use_cpp=True)._pcg_solve(
        rhs,
        A=matrix,
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=4 * n,
        track=True,
    )

    torch.testing.assert_close(solution, torch.linalg.solve(matrix, rhs), rtol=1e-11, atol=1e-11)
    assert int(iterations.item()) <= n + 1
    assert residual.dtype == torch.float64
    assert float(residual.item()) <= 1e-11 * float(torch.linalg.vector_norm(rhs).item())


def test_python_pcg_uses_hermitian_dense_preconditioner(monkeypatch):
    n = 8
    matrix = _complex_hpd(n, seed=201)
    rhs = _complex_vector(n, seed=202)
    inverse = torch.linalg.inv(matrix)
    monkeypatch.setattr(linalg_module, "_resolve_cpp_solver", lambda: (False, None))

    solution, (iterations, residual) = _PythonPCG()._pcg_solve(
        rhs,
        matvec=lambda vector: matrix @ vector,
        M_inv=inverse,
        n=n,
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=4 * n,
        track=True,
    )

    torch.testing.assert_close(solution, torch.linalg.solve(matrix, rhs), rtol=1e-11, atol=1e-11)
    assert int(iterations.item()) == 1
    assert float(residual.item()) <= 1e-11 * float(torch.linalg.vector_norm(rhs).item())


def test_flexible_python_pcg_preserves_complex_beta_phase():
    n = 8
    matrix = _complex_hpd(n, seed=601)
    rhs = _complex_vector(n, seed=602)
    identity = torch.eye(n, dtype=matrix.dtype)
    direction = _complex_vector(n, seed=603)
    direction = direction / torch.linalg.vector_norm(direction)
    rank_one = direction[:, None] @ direction.conj()[None, :]
    preconditioners = (
        torch.linalg.inv(matrix + 2.0 * identity),
        torch.linalg.inv(matrix + 0.5 * identity + 8.0 * rank_one),
    )
    preconditioned = []
    search_directions = []

    def variable_preconditioner(residual):
        operator = preconditioners[len(preconditioned) % len(preconditioners)]
        result = operator @ residual
        preconditioned.append(result.clone())
        return result

    def recording_matvec(vector):
        search_directions.append(vector.clone())
        return matrix @ vector

    solution, (_iterations, residual) = _PythonPCG()._pcg_solve(
        rhs,
        matvec=recording_matvec,
        M_inv=variable_preconditioner,
        n=n,
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=4 * n,
        track=True,
        flexible=True,
    )

    p0, p1 = search_directions[:2]
    z0, z1 = preconditioned[:2]
    Ap0 = matrix @ p0
    rz0 = torch.vdot(rhs, z0).real
    alpha0 = rz0 / torch.vdot(p0, Ap0).real
    beta_oracle = -alpha0 * torch.vdot(Ap0, z1) / rz0
    p1_oracle = z1 + beta_oracle * p0

    # The varying preconditioner produces a genuinely complex cross term.
    assert abs(float(torch.vdot(z1, Ap0).imag)) > 1e-4
    torch.testing.assert_close(p1, p1_oracle, rtol=1e-12, atol=1e-12)
    assert abs(torch.vdot(p0, matrix @ p1)) <= 1e-12 * (
        torch.linalg.vector_norm(p0) * torch.linalg.vector_norm(matrix @ p1)
    )
    torch.testing.assert_close(solution, torch.linalg.solve(matrix, rhs), rtol=1e-10, atol=1e-10)
    assert float(residual.item()) <= 1e-11 * float(torch.linalg.vector_norm(rhs).item())


def test_python_pcg_preserves_real_dense_solve_contract(monkeypatch):
    generator = torch.Generator().manual_seed(301)
    n = 10
    raw = torch.randn(n + 4, n, dtype=torch.float64, generator=generator)
    matrix = raw.mT @ raw + torch.diag(torch.linspace(0.5, 1.5, n, dtype=torch.float64))
    rhs = torch.randn(n, dtype=torch.float64, generator=generator)
    monkeypatch.setattr(linalg_module, "_resolve_cpp_solver", lambda: (False, None))

    solution, (_iterations, residual) = _PythonPCG()._pcg_solve(
        rhs,
        A=matrix,
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=4 * n,
        track=True,
    )

    torch.testing.assert_close(solution, torch.linalg.solve(matrix, rhs), rtol=1e-11, atol=1e-11)
    assert float(residual.item()) <= 1e-11 * float(torch.linalg.vector_norm(rhs).item())


def test_schur_inner_cg_matches_complex_dense_oracle():
    n = 7
    matrix = _complex_hpd(n, seed=401)
    keep = torch.tensor([0, 3, 5], dtype=torch.long)
    elim = torch.tensor([1, 2, 4, 6], dtype=torch.long)
    damping = torch.linspace(0.5, 1.2, n, dtype=torch.float64)
    lam = 0.3
    operator = SchurJTJ(
        DenseJTJ(matrix),
        keep,
        elim,
        D_union=damping,
        lam=lam,
        prefer_dense=False,
        inner_tol=1e-13,
        inner_maxiter=50,
    )
    rhs = _complex_vector(int(elim.numel()), seed=402)
    eliminated = matrix.index_select(0, elim).index_select(1, elim)
    eliminated = eliminated + lam * torch.diag(damping.index_select(0, elim)).to(matrix.dtype)

    torch.testing.assert_close(
        operator._cg_solve_ee(rhs),
        torch.linalg.solve(eliminated, rhs),
        rtol=1e-10,
        atol=1e-10,
    )


def test_hard_schur_pcg_matches_complex_dense_oracle():
    n = 8
    matrix = _complex_hpd(n, seed=501)
    rhs = _complex_vector(n, seed=502)
    hard = torch.tensor([1, 5, 3], dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask.index_fill_(0, hard, False)
    complement = torch.arange(n, dtype=torch.long)[mask]
    hard_matrix = matrix.index_select(0, hard).index_select(1, hard)

    result = solve_hard_schur_system(
        lambda vector: matrix @ vector,
        rhs,
        hard_indices=hard,
        complement_indices=complement,
        hard_cholesky=torch.linalg.cholesky(hard_matrix),
        rtol=1e-12,
        atol=0.0,
        minit=0,
        maxit=4 * n,
        true_residual_every=1,
    )

    torch.testing.assert_close(result.x, torch.linalg.solve(matrix, rhs), rtol=1e-10, atol=1e-10)
    assert result.full_relres < 1e-10
