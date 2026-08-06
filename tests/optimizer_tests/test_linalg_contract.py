# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin


class _DummyLinalg(LinearAlgebraMixin):
    def __init__(self):
        self.state = {"iter": 0}
        self.spla_enable = False
        self.spla_allow_explicit = False
        self.use_cpp_pcg = False
        self.tiny = 1e-12
        self.linalg_invariant_checks_enable = True
        self.linalg_invariant_check_every = 1
        self.linalg_symmetry_probes = 3
        self.linalg_symmetry_rel_tol = 5e-3
        self.linalg_diag_min_floor = 0.0
        self.strategy_quality_gate_enable = True
        self.strategy_quality_relres_factor = 10.0


class _IdentityJTJ:
    def __init__(self, n: int, device: torch.device, dtype: torch.dtype):
        self.shape = (n, n)
        self.has_dense = False
        self._diag = torch.ones(n, device=device, dtype=dtype)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return v

    def diag(self) -> torch.Tensor:
        return self._diag


class _AbortAfterDiagCheck(RuntimeError):
    pass


class _StateProbeLinalg(LinearAlgebraMixin):
    def __init__(self):
        self.state = {"iter": 0}
        self.spla_enable = False
        self.spla_allow_explicit = False
        self.use_cpp_pcg = False
        self.parameter_scaling = False
        self.tiny = 1e-12
        self.vtiny = 1e-16
        self.timing_profile_enable = False
        self._A_ops_global = ["global_sentinel"]
        self.constraints = type("DummyConstraints", (), {"has_eq": lambda _self: False})()

    def _diag_invariants_ok(self, diag_A: torch.Tensor) -> bool:
        raise _AbortAfterDiagCheck("stop after operator snapshot")


class _DirectCholeskyProbeLinalg(LinearAlgebraMixin):
    def __init__(self):
        self.state = {"iter": 0}
        self.lambda_scheme = "marquardt"
        self.use_rho_with_marquardt = False
        self.tiny = 1e-12
        self.strategy_quality_gate_enable = True
        self.strategy_quality_relres_factor = 10.0
        self.linalg_symmetry_rel_tol = 5e-3


class _DenseJTJ:
    def __init__(self, A: torch.Tensor):
        self.A = A
        self.shape = tuple(A.shape)
        self.has_dense = True

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self.A @ v

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        return self.A @ V

    def diag(self) -> torch.Tensor:
        return torch.diag(self.A)

    def dense(self) -> torch.Tensor:
        return self.A


class _SPLADirectGateLinalg(LinearAlgebraMixin):
    def __init__(self):
        self.state = {"iter": 0}
        self.spla_enable = True
        self.spla_allow_explicit = False
        self.spla_direct_nmax = 8
        self.use_cpp_pcg = False
        self.parameter_scaling = False
        self.tiny = 1e-12
        self.vtiny = 1e-16
        self.timing_profile_enable = False
        self.lambda_scheme = "marquardt"
        self.use_rho_with_marquardt = False
        self.enable_overdamped_grad_step = False
        self.overdamped_grad_ratio = 1e99
        self.enable_block_precond = False
        self.precond_when = "never"
        self.direct_cholesky = True
        self.LM_strategy = "matfree"
        self.total_parameters = 2
        self.constraints = type("DummyConstraints", (), {"has_eq": lambda _self: False})()
        self.linalg_invariant_checks_enable = True
        self.linalg_invariant_check_every = 1
        self.linalg_invariant_strict = False
        self.linalg_symmetry_probes = 1
        self.linalg_symmetry_rel_tol = 5e-3
        self.linalg_diag_min_floor = 0.0
        self.strategy_quality_gate_enable = True
        self.strategy_quality_relres_factor = 10.0


def test_pcg_accepts_maxiter_alias_and_records_info():
    opt = _DummyLinalg()
    A = torch.eye(5, dtype=torch.float64)
    b = torch.randn(5, dtype=torch.float64)

    def _fake_pcg_solver(rhs, **kwargs):
        assert int(kwargs.get("maxit", -1)) == 8
        return rhs.clone(), (torch.tensor(2), torch.tensor(0.0, dtype=rhs.dtype))

    opt._pcg_solve = _fake_pcg_solver
    x, (its, _res) = opt._pcg(b, A=A, maxiter=8, track=True)

    assert torch.allclose(x, b, atol=1e-8, rtol=1e-8)
    assert int(its.item()) >= 0
    info = opt.state.get("pcg_info", {})
    assert int(info.get("maxit", -1)) == 8
    assert str(info.get("solver", "")) == "pcg"


def test_pcg_rejects_conflicting_maxit_and_maxiter():
    opt = _DummyLinalg()
    A = torch.eye(3, dtype=torch.float64)
    b = torch.randn(3, dtype=torch.float64)

    with pytest.raises(ValueError, match="conflicting"):
        opt._pcg(b, A=A, maxit=4, maxiter=6, track=False)


def test_spla_plain_fallback_routes_do_not_force_exact_matvec_recompute():
    class _SPLAFallbackProbe(LinearAlgebraMixin):
        def __init__(self, route: str):
            self.state = {"iter": 0}
            self.spla_enable = True
            self.spla_allow_explicit = False
            self.use_cpp_pcg = False
            self.tiny = 1e-12
            self.route = str(route)

        def _pcg_solve_SPLA(self, b, **_kwargs):
            self.state["spla_route_label"] = self.route
            return b.clone(), (torch.tensor(1), torch.tensor(0.0, dtype=b.dtype))

    b = torch.ones(3, dtype=torch.float64)
    matvec_calls = {"n": 0}

    def counted_matvec(v):
        matvec_calls["n"] += 1
        return v

    for route in ("cost_skipped_plain_pcg", "no_candidate_plain_pcg", "base_pilot_plain_pcg", "base_pilot_block_pcg"):
        matvec_calls["n"] = 0
        opt = _SPLAFallbackProbe(route)
        x, (_its, _res) = opt._pcg(b, matvec=counted_matvec, n=3, track=True)
        torch.testing.assert_close(x, b)
        assert matvec_calls["n"] == 0

    matvec_calls["n"] = 0
    opt = _SPLAFallbackProbe("generic_ritz_balancing")
    x, (_its, _res) = opt._pcg(b, matvec=counted_matvec, n=3, track=True)
    torch.testing.assert_close(x, b)
    assert matvec_calls["n"] == 1


def test_symmetry_probe_detects_nonsymmetric_matvec():
    opt = _DummyLinalg()

    A_sym = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
    A_nonsym = torch.tensor([[1.0, 2.0], [0.0, 1.0]], dtype=torch.float64)

    sym_err = opt._symmetry_relerr_matvec(
        lambda v: A_sym @ v, n=2, device=A_sym.device, dtype=A_sym.dtype
    )
    nonsym_err = opt._symmetry_relerr_matvec(
        lambda v: A_nonsym @ v, n=2, device=A_nonsym.device, dtype=A_nonsym.dtype
    )

    assert sym_err < 1e-12
    assert nonsym_err > 1e-3


def test_diag_invariants_and_quality_gate():
    opt = _DummyLinalg()

    assert opt._diag_invariants_ok(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert not opt._diag_invariants_ok(torch.tensor([-1.0, 2.0, 3.0], dtype=torch.float64))

    assert opt._strategy_quality_ok(relres=5e-3, rtol=1e-3, symmetry_relerr=1e-4)
    assert not opt._strategy_quality_ok(relres=2e-2, rtol=1e-3, symmetry_relerr=1e-4)
    assert not opt._strategy_quality_ok(relres=5e-3, rtol=1e-3, symmetry_relerr=1e-1)

    opt.strategy_quality_gate_enable = False
    assert opt._strategy_quality_ok(relres=1.0, rtol=1e-6, symmetry_relerr=1.0)


def test_lm_linear_step_preserves_global_operator_bookkeeping():
    opt = _StateProbeLinalg()
    dtype = torch.float64
    device = torch.device("cpu")
    g = torch.ones(4, dtype=dtype, device=device)
    op = _IdentityJTJ(4, device=device, dtype=dtype)

    with pytest.raises(_AbortAfterDiagCheck, match="operator snapshot"):
        opt._lm_linear_step([op], g, n=4, lam=1.0)

    # `_A_ops_global` is owned by block assembly and must not be clobbered
    # by local linear-system solves.
    assert opt._A_ops_global == ["global_sentinel"]
    assert "_A_ops_unscaled" in opt.state
    assert "_Aop_unscaled_sum" in opt.state


def test_spla_direct_nmax_uses_dense_solve_from_matfree_strategy():
    opt = _SPLADirectGateLinalg()
    A = torch.tensor([[2.0, 0.25], [0.25, 3.0]], dtype=torch.float64)
    g = torch.tensor([1.0, -2.0], dtype=torch.float64)
    lam = 0.1
    h, its, _pred, _full = opt._lm_linear_step([_DenseJTJ(A)], g, n=2, lam=lam, verbose=False)
    D_lm = torch.diag(A).clamp_min(torch.diag(A).median())
    expected = torch.linalg.solve(A + lam * torch.diag(D_lm), -g)
    torch.testing.assert_close(h, expected, rtol=1e-12, atol=1e-12)
    assert int(its) == 0
    assert opt.state["spla_direct_nmax_used"] is True
    assert opt.state["spla_branch"] == "direct_factorization"
    assert opt.state["spla_route_label"] == "direct_factorization"
    assert opt.state["spla_route_status"] == "direct"
    assert opt.state["spla_solve_status"] == "final_residual_certified"
    assert opt.state["spla_linear_status"] == "residual_certified"
    assert opt.state["spla_direct_factorization_used"] is True
    assert opt.state["lm_strategy_last"] == "spla_direct_nmax"


def test_dense_damped_cholesky_solve_rejects_failed_factorization():
    opt = _DirectCholeskyProbeLinalg()
    JTJ = torch.full((2, 2), float("nan"), dtype=torch.float64)
    g = torch.ones(2, dtype=torch.float64)

    with pytest.raises(RuntimeError, match="Damped Cholesky direct solve failed"):
        opt._dense_damped_cholesky_solve(JTJ, g, lam=1.0, D_lm=torch.ones_like(g))


def test_dense_direct_solve_falls_back_when_cholesky_residual_is_bad():
    opt = _DirectCholeskyProbeLinalg()
    opt.strategy_quality_gate_enable = False
    JTJ = torch.tensor([[5.0, 100.0], [0.0, 5.0]], dtype=torch.float64)
    g = torch.tensor([1.0, -2.0], dtype=torch.float64)
    D_lm = torch.zeros_like(g)
    A = opt._dense_damped_matrix(JTJ, lam=0.0, D_lm=D_lm)

    h, _its, _pred, meta = opt._dense_direct_solve(
        JTJ,
        g,
        lam=0.0,
        D_lm=D_lm,
        A=A,
        rtol=1e-10,
        symmetry_relerr=0.0,
        allow_cholesky=True,
    )

    relres = opt._dense_direct_relres(A, h, -g)
    assert meta["method"] == "dense_solve"
    assert meta["cholesky_rejected"]
    assert relres < 1e-12


def test_dense_direct_solve_falls_back_when_cholesky_factorization_fails():
    opt = _DirectCholeskyProbeLinalg()
    JTJ = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    g = torch.tensor([1.0, 2.0], dtype=torch.float64)
    D_lm = torch.zeros_like(g)
    A = opt._dense_damped_matrix(JTJ, 0.0, D_lm)

    h, _its, _pred, meta = opt._dense_direct_solve(
        JTJ,
        g,
        0.0,
        D_lm=D_lm,
        A=A,
        rtol=1e-10,
        symmetry_relerr=None,
        allow_cholesky=True,
    )

    assert meta["method"] == "dense_solve"
    assert meta["cholesky_failed"]
    assert opt._dense_direct_relres(A, h, -g) < 1e-12


def test_high_damping_still_uses_direct_cholesky():
    opt = _DirectCholeskyProbeLinalg()
    torch.manual_seed(12)
    J = torch.randn(32, 8, dtype=torch.float64)
    JTJ = J.T @ J
    g = torch.randn(8, dtype=torch.float64)
    D_lm = JTJ.diagonal().clamp_min(1e-12)
    lam = 1e8
    A = opt._dense_damped_matrix(JTJ, lam, D_lm)

    h, _its, _pred, meta = opt._dense_direct_solve(
        JTJ,
        g,
        lam,
        D_lm=D_lm,
        A=A,
        rtol=1e-10,
        symmetry_relerr=0.0,
        allow_cholesky=True,
    )

    assert meta["method"] == "direct_cholesky"
    assert opt._dense_direct_relres(A, h, -g) < 1e-10


def test_dense_direct_cholesky_uses_tight_residual_gate_even_when_lm_rtol_is_loose():
    opt = _DirectCholeskyProbeLinalg()
    opt.linalg_invariant_checks_enable = False
    JTJ = torch.tensor([[100.0, 50.0], [0.0, 100.0]], dtype=torch.float64)
    g = torch.tensor([1.0, 2.0], dtype=torch.float64)
    D_lm = torch.zeros_like(g)
    A = opt._dense_damped_matrix(JTJ, 0.0, D_lm)

    h, _its, _pred, meta = opt._dense_direct_solve(
        JTJ,
        g,
        0.0,
        D_lm=D_lm,
        A=A,
        rtol=0.1,
        symmetry_relerr=0.0,
        allow_cholesky=True,
    )

    assert meta["method"] == "dense_solve"
    assert meta["cholesky_rejected"]
    assert opt._dense_direct_relres(A, h, -g) < 1e-12


def test_dense_direct_solve_rejects_nonfinite_dense_candidate():
    opt = _DirectCholeskyProbeLinalg()
    JTJ = torch.full((2, 2), float("nan"), dtype=torch.float64)
    g = torch.ones(2, dtype=torch.float64)
    D_lm = torch.ones_like(g)
    A = opt._dense_damped_matrix(JTJ, 1.0, D_lm)

    with pytest.raises(RuntimeError, match="Dense direct solve failed"):
        opt._dense_direct_solve(
            JTJ,
            g,
            1.0,
            D_lm=D_lm,
            A=A,
            rtol=1e-10,
            symmetry_relerr=None,
            allow_cholesky=True,
        )


def test_extra_ridged_cholesky_fallback_is_residual_gated():
    opt = _DirectCholeskyProbeLinalg()
    A = torch.diag(torch.tensor([-1.0, 1.0], dtype=torch.float64))
    rhs = torch.ones(2, dtype=torch.float64)

    with pytest.raises(RuntimeError, match="residual gate"):
        opt._dense_extra_ridged_cholesky_fallback(
            A,
            rhs,
            rtol=1e-12,
            symmetry_relerr=None,
            tiny=1e-12,
            max_chol_tries=8,
        )
