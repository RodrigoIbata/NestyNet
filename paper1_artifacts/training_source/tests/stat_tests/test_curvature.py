# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""``nestynet.stat.Curvature``: H = J^T J + P, its spectrum, and its draws.

Three things are load-bearing and each is checked here directly:

* H is built from the *converged standardized* Jacobian plus an explicit
  persistent prior, and transient LM damping never enters it;
* the eigendecomposition truncates near-null directions by relative
  eigenvalue, and every solve is the pseudo-inverse on the retained subspace;
* the posterior and bootstrap draw flavors are genuinely different objects
  whenever the prior matters, both analytically and in sampled covariance.
"""

from __future__ import annotations

import math

import pytest
import torch

import nestynet
from nestynet.stat import Curvature

DTYPE = torch.float64


def _random_jacobian(rows=200, cols=8, seed=123):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, cols, generator=generator, dtype=DTYPE)


# ----------------------------------------------------------------------
# H = J^T J + P


def test_hessian_is_exactly_gauss_newton_plus_prior():
    J = _random_jacobian()
    assert torch.equal(Curvature(J).H, 0.5 * ((J.T @ J) + (J.T @ J).T))

    prior = torch.linspace(0.5, 4.0, J.shape[1], dtype=DTYPE)
    expected = J.T @ J + torch.diag(prior)
    assert torch.allclose(Curvature(J, prior_precision=prior).H, expected,
                          rtol=0.0, atol=1e-12)


def test_prior_scalar_vector_and_matrix_forms_agree():
    J = _random_jacobian(cols=5)
    n = J.shape[1]
    scalar = Curvature(J, prior_precision=3.0)
    vector = Curvature(J, prior_precision=torch.full((n,), 3.0, dtype=DTYPE))
    dense = Curvature(J, prior_precision=3.0 * torch.eye(n, dtype=DTYPE))
    assert torch.allclose(scalar.H, vector.H, rtol=0.0, atol=1e-12)
    assert torch.allclose(scalar.H, dense.H, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("bad", [
    torch.zeros(3, dtype=DTYPE),                 # wrong diagonal length
    torch.zeros((3, 4), dtype=DTYPE),            # wrong matrix shape
])
def test_prior_shape_is_validated(bad):
    with pytest.raises(ValueError):
        Curvature(_random_jacobian(cols=5), prior_precision=bad)


def test_jacobian_must_be_two_dimensional():
    with pytest.raises(ValueError, match="must be 2-D"):
        Curvature(torch.zeros(4, dtype=DTYPE))


def test_curvature_from_a_converged_fit_excludes_lm_damping(small_fit):
    """The statistical H is the converged standardized J^T J, never H + lambda*I.

    Damping is a steering wheel, not a probability distribution.  Two
    independent signatures are checked: H reproduces the standardized
    Gauss-Newton product to machine precision, and the near-null end of the
    spectrum survives *unlifted* -- any positive damping floor would raise
    every eigenvalue and destroy the 16-decade spread that makes the
    truncation meaningful.
    """
    from nestynet.stat import SisterModel

    model, _optimizer, X, Y, sigma = small_fit
    adaptor = nestynet.adaptors.SegmentedAdaptor(model)
    J_std = adaptor.dense_jacobian((X, Y, None)).detach() / sigma.reshape(-1).unsqueeze(1)
    expected = J_std.T @ J_std

    curvature = SisterModel.from_fit(model, X, Y, sigma, rcond=1e-10).curvature
    assert torch.allclose(curvature.H, 0.5 * (expected + expected.T),
                          rtol=0.0, atol=1e-9 * float(expected.abs().max()))

    smallest = float(curvature.evals_all.abs().min())
    assert smallest / curvature.lambda_max < 1e-12, (
        "near-null curvature directions look lifted; damping may have leaked into H"
    )
    assert curvature.n_truncated > 0

    assert curvature.J.dtype is torch.float64
    assert not curvature.J.requires_grad


# ----------------------------------------------------------------------
# Posterior vs bootstrap draw flavors


def test_posterior_covariance_matches_the_normal_equations():
    J = _random_jacobian()
    curvature = Curvature(J)
    expected = torch.linalg.inv(J.T @ J)
    assert curvature.rank == J.shape[1]
    assert torch.allclose(curvature.posterior_cov(), expected, rtol=1e-8, atol=1e-12)

    m = torch.arange(1.0, J.shape[1] + 1.0, dtype=DTYPE)
    assert curvature.scalar_variance(m) == pytest.approx(float(m @ expected @ m), rel=1e-10)
    assert torch.allclose(curvature.solve(m), expected @ m, rtol=1e-8, atol=1e-12)


def test_posterior_and_bootstrap_fork_apart_once_a_prior_matters():
    J = _random_jacobian()
    prior = 5.0 * torch.eye(J.shape[1], dtype=DTYPE)
    curvature = Curvature(J, prior_precision=prior)

    Hinv = torch.linalg.inv(J.T @ J + prior)
    boot = Hinv @ (J.T @ J) @ Hinv
    assert torch.allclose(curvature.posterior_cov(), Hinv, rtol=1e-8, atol=1e-12)
    assert torch.allclose(curvature.bootstrap_cov(), boot, rtol=1e-8, atol=1e-12)
    assert not torch.allclose(curvature.posterior_cov(), curvature.bootstrap_cov(), rtol=1e-3)

    m = torch.arange(1.0, J.shape[1] + 1.0, dtype=DTYPE)
    assert curvature.scalar_variance(m, "posterior") == pytest.approx(float(m @ Hinv @ m), rel=1e-10)
    assert curvature.scalar_variance(m, "bootstrap") == pytest.approx(float(m @ boot @ m), rel=1e-10)


def test_flavors_coincide_without_a_prior():
    """H^+ and H^+ J^T J H^+ are the same object in the unregularized full-rank limit."""
    J = _random_jacobian(rows=60, cols=6, seed=31)
    curvature = Curvature(J)
    assert torch.allclose(curvature.posterior_cov(), curvature.bootstrap_cov(),
                          rtol=1e-8, atol=1e-12)


def test_parameter_factor_reproduces_each_flavor_covariance():
    J = _random_jacobian(rows=60, cols=4, seed=7)
    curvature = Curvature(J, prior_precision=0.7)
    for flavor, cov in (("posterior", curvature.posterior_cov()),
                        ("bootstrap", curvature.bootstrap_cov())):
        Q = curvature.parameter_factor(flavor)
        assert torch.allclose(Q @ Q.T, cov, rtol=1e-8, atol=1e-12), flavor


def test_sampled_covariances_converge_to_each_flavor():
    J = _random_jacobian(rows=80, cols=3, seed=5)
    curvature = Curvature(J, prior_precision=1.0)
    for flavor, cov in (("posterior", curvature.posterior_cov()),
                        ("bootstrap", curvature.bootstrap_cov())):
        draws = curvature.sample(200_000, flavor=flavor,
                                 generator=torch.Generator().manual_seed(11))
        assert draws.shape == (200_000, curvature.n_params)
        assert draws.dtype is torch.float64
        empirical = draws.T @ draws / draws.shape[0]
        scale = cov.diag().sqrt()
        relative = (empirical - cov).abs() / scale.outer(scale)
        assert float(relative.max()) < 0.05, (flavor, float(relative.max()))


@pytest.mark.parametrize("method,args", [
    ("sample", (4,)),
    ("scalar_variance", (torch.ones(8, dtype=DTYPE),)),
    ("parameter_factor", ()),
])
def test_unknown_flavor_is_rejected(method, args):
    curvature = Curvature(_random_jacobian())
    with pytest.raises(ValueError, match="unknown flavor"):
        getattr(curvature, method)(*args, "kalman")


# ----------------------------------------------------------------------
# Eigendecomposition and truncation


def test_gauge_direction_is_truncated_and_solves_stay_in_the_retained_subspace():
    """A column duplicated in J is an exact gauge direction: it must drop out."""
    J = _random_jacobian(rows=50, cols=4, seed=17)
    J = torch.cat([J, J[:, :1]], dim=1)  # column 4 duplicates column 0
    curvature = Curvature(J, rcond=1e-10)
    assert curvature.rank == 4
    assert curvature.n_truncated == 1

    gauge = torch.zeros(5, dtype=DTYPE)
    gauge[0], gauge[4] = 1.0, -1.0  # H @ gauge == 0
    assert float((curvature.H @ gauge).abs().max()) < 1e-8
    assert float(curvature.solve(gauge).abs().max()) < 1e-8
    assert curvature.scalar_variance(gauge) < 1e-16

    # ...and the pseudo-inverse is exactly the truncated-spectrum one.
    assert torch.allclose(curvature.posterior_cov(),
                          torch.linalg.pinv(curvature.H, hermitian=True),
                          rtol=1e-6, atol=1e-10)


def test_rank_zero_path_is_reachable_and_total():
    curvature = Curvature(_random_jacobian(rows=10, cols=3, seed=9), rcond=math.inf)
    assert curvature.rank == 0 and curvature.n_truncated == 3
    b = torch.ones(3, dtype=DTYPE)
    assert torch.equal(curvature.solve(b), torch.zeros(3, dtype=DTYPE))
    assert curvature.scalar_variance(b) == 0.0
    assert curvature.sample(5).shape == (5, 3)
    assert "rank=0" in curvature.spectrum_report()


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_rcond_is_validated(bad):
    with pytest.raises(ValueError, match="rcond"):
        Curvature(_random_jacobian(), rcond=bad)


def test_scalar_variance_path_matches_refactorized_cutoffs():
    J = _random_jacobian(rows=50, cols=5, seed=13)
    curvature = Curvature(J)
    m = torch.arange(1.0, 6.0, dtype=DTYPE)
    for flavor in ("posterior", "bootstrap"):
        for record in curvature.scalar_variance_path(m, [1e-14, 1e-3, 0.5], flavor=flavor):
            refactorized = Curvature(J, rcond=record["rcond"])
            assert record["rank"] == refactorized.rank
            assert record["variance"] == pytest.approx(
                refactorized.scalar_variance(m, flavor=flavor), rel=1e-10, abs=1e-14
            )
            assert record["std"] == pytest.approx(record["variance"] ** 0.5, rel=1e-12)


def test_spectrum_report_mentions_rank_and_truncation():
    report = Curvature(_random_jacobian(cols=6)).spectrum_report()
    assert "rank=6" in report and "eigenvalue range" in report


# ----------------------------------------------------------------------
# Signed data response


def test_parameter_response_carries_the_residual_sign_convention():
    """NestyNet stores J_r = -J_f, so dtheta = -H^+ J_r^T d(y/sigma)."""
    J = _random_jacobian(rows=40, cols=4, seed=23)
    curvature = Curvature(J)
    delta = torch.linspace(-1.0, 1.0, J.shape[0], dtype=DTYPE)
    expected = -torch.linalg.inv(J.T @ J) @ J.T @ delta
    assert torch.allclose(curvature.parameter_response_to_data(delta), expected,
                          rtol=1e-8, atol=1e-12)
    with pytest.raises(ValueError, match="standardized_delta"):
        curvature.parameter_response_to_data(torch.ones(3, dtype=DTYPE))


# ----------------------------------------------------------------------
# Stationarity


def test_stationarity_certifies_a_converged_fit(small_fit, sister):
    model, _optimizer, X, Y, sigma = small_fit
    residual = ((Y - model(X)) / sigma).detach().reshape(-1)
    report = sister.curvature.stationarity(residual)
    assert report.stationary
    assert report.score_rms < 1e-3
    assert report.standardized_data_correction_rms < 1e-3


def test_stationarity_rejects_a_displaced_point(small_fit, sister):
    model, _optimizer, X, Y, sigma = small_fit
    residual = ((Y - model(X)) / sigma).detach().reshape(-1) + 5.0
    report = sister.curvature.stationarity(residual)
    assert not report.stationary
    assert report.standardized_data_correction_rms > 1e-3


def test_stationarity_matches_the_full_rank_normal_equations():
    J = _random_jacobian(rows=40, cols=4, seed=29)
    curvature = Curvature(J)
    residual = torch.linspace(-0.5, 0.5, J.shape[0], dtype=DTYPE)
    gradient = J.T @ residual
    correction = torch.linalg.solve(J.T @ J, gradient)

    report = curvature.stationarity(residual)
    assert report.score == pytest.approx(float(gradient @ correction) ** 0.5, rel=1e-9)
    assert report.parameter_correction_norm == pytest.approx(
        float(correction.norm()), rel=1e-9
    )
    assert report.discarded_gradient_norm < 1e-8


def test_stationarity_includes_the_persistent_prior_gradient():
    J = _random_jacobian(rows=40, cols=4, seed=29)
    curvature = Curvature(J, prior_precision=2.0)
    residual = torch.linspace(-0.5, 0.5, J.shape[0], dtype=DTYPE)
    prior_gradient = -(J.T @ residual)  # cancels the likelihood gradient exactly

    with_prior = curvature.stationarity(residual, prior_gradient=prior_gradient)
    without = curvature.stationarity(residual)
    assert with_prior.normal_gradient_norm < 1e-10
    assert without.normal_gradient_norm > 1e-3
    assert with_prior.stationary


def test_stationarity_can_gate_on_the_discarded_gradient():
    """Gradient living purely in the truncated subspace is a rank warning by default."""
    J = _random_jacobian(rows=50, cols=4, seed=17)
    J = torch.cat([J, J[:, :1]], dim=1)
    curvature = Curvature(J, rcond=1e-10)
    gauge = torch.zeros(5, dtype=DTYPE)
    gauge[0], gauge[4] = 1.0, -1.0

    residual = torch.zeros(J.shape[0], dtype=DTYPE)
    lenient = curvature.stationarity(residual, prior_gradient=gauge)
    assert lenient.stationary                       # function-space effect is nil
    assert lenient.discarded_gradient_fraction > 0.9
    assert lenient.discarded_gradient_ok            # warning only

    strict = curvature.stationarity(residual, prior_gradient=gauge,
                                    discarded_gradient_rtol=1e-6)
    assert not strict.discarded_gradient_ok
    assert not strict.stationary


@pytest.mark.parametrize("kwargs,match", [
    ({"standardized_residual": torch.ones(3, dtype=DTYPE)}, "standardized_residual"),
    ({"standardized_residual": torch.full((200,), float("nan"), dtype=DTYPE)}, "finite"),
    ({"standardized_residual": torch.zeros(200, dtype=DTYPE),
      "prior_gradient": torch.ones(3, dtype=DTYPE)}, "prior_gradient"),
    ({"standardized_residual": torch.zeros(200, dtype=DTYPE),
      "correction_rms_tol": -1.0}, "correction_rms_tol"),
    ({"standardized_residual": torch.zeros(200, dtype=DTYPE),
      "discarded_gradient_rtol": -1.0}, "discarded_gradient_rtol"),
])
def test_stationarity_validates_its_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Curvature(_random_jacobian()).stationarity(**kwargs)
