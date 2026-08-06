# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""``nestynet.stat.SisterModel`` on a real (small) converged NestyNet fit.

The load-bearing check is ordering consistency: the analytic prediction
Jacobian is produced in adaptor-facing OSTP order while the model stores its
flat vector in TSOP, and the sister converts between them internally.  If any
ordering or cache-refresh assumption were wrong,
``test_prediction_jacobian_matches_finite_difference`` fails loudly.  Never
delete it.

The rest covers what the sister is for: coherent function draws, pushforward
posteriors for derived quantities, the one-solve ``sigma_M^2 = m^T H^+ m``,
and the uncertainty eigenfunctions.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nestynet.default_setup import dtype
from nestynet.stat import SisterModel, interval, weak_scale_prior

# ----------------------------------------------------------------------
# Ordering: analytic Jacobians against the sister's own perturbation path


def test_prediction_jacobian_matches_finite_difference(sister, query_points):
    Jf = sister.prediction_jacobian(query_points)
    assert Jf.shape == (query_points.shape[0], sister.curvature.n_params)
    step = 1e-6
    for column in range(Jf.shape[1]):
        delta = torch.zeros(Jf.shape[1], dtype=dtype)
        delta[column] = step
        with sister.perturbed(delta) as predict:
            plus = predict(query_points).reshape(-1)
        with sister.perturbed(-delta) as predict:
            minus = predict(query_points).reshape(-1)
        finite = (plus - minus) / (2.0 * step)
        assert torch.allclose(finite, Jf[:, column], rtol=2e-5, atol=1e-7), column


def test_prediction_gradient_jacobian_matches_finite_difference(sister, query_points):
    Jg = sister.prediction_gradient_jacobian(query_points)
    assert Jg.shape == (query_points.shape[0], sister.curvature.n_params)
    step = 1e-6

    def input_gradient():
        x = query_points.clone().requires_grad_(True)
        value = sister.model(x).sum()
        return torch.autograd.grad(value, x)[0].detach().reshape(-1)

    base = input_gradient()
    for column in range(Jg.shape[1]):
        delta = torch.zeros(Jg.shape[1], dtype=dtype)
        delta[column] = step
        with sister.perturbed(delta):
            plus = input_gradient()
        finite = (plus - base) / step
        assert torch.allclose(finite, Jg[:, column], rtol=1e-4,
                              atol=1e-5 * max(1.0, float(Jg[:, column].abs().max()))), column


def test_fitted_parameters_are_restored_even_on_exception(sister, query_points):
    before = [p.detach().clone() for p in sister.model.parameters()]
    kick = torch.ones(sister.curvature.n_params, dtype=dtype)
    with pytest.raises(RuntimeError, match="deliberate"):
        with sister.perturbed(kick) as predict:
            predict(query_points)
            raise RuntimeError("deliberate")
    for parameter, snapshot in zip(sister.model.parameters(), before):
        assert torch.equal(parameter.detach(), snapshot)

    sister.function_draws(query_points, n=5, mode="nonlinear",
                          generator=torch.Generator().manual_seed(0))
    for parameter, snapshot in zip(sister.model.parameters(), before):
        assert torch.equal(parameter.detach(), snapshot)


def test_flat_parameter_count_mismatch_is_rejected(sister):
    with pytest.raises(ValueError, match="flat parameter count mismatch"):
        SisterModel(sister.model, sister.curvature,
                    torch.zeros(sister.theta_tsop_hat.numel() + 1, dtype=dtype))


def test_from_fit_validates_flavor_and_sigma(small_fit):
    model, _optimizer, X, Y, sigma = small_fit
    with pytest.raises(ValueError, match="unknown flavor"):
        SisterModel.from_fit(model, X, Y, sigma, flavor="kalman")
    with pytest.raises(ValueError, match="sigma has"):
        SisterModel.from_fit(model, X, Y, sigma[:3])


# ----------------------------------------------------------------------
# Coherent function draws


def test_function_draws_are_coherent_curves_not_pointwise_bars(sister):
    """One parameter perturbation per draw: the whole curve moves together."""
    cloud = torch.linspace(-1.8, 1.8, 24, dtype=dtype).unsqueeze(1)
    generator = torch.Generator().manual_seed(3)
    draws = sister.function_draws(cloud, n=4000, mode="linear", generator=generator)
    assert draws.shape == (4000, cloud.shape[0])

    centered = draws - draws.mean(dim=0, keepdim=True)
    empirical = centered.T @ centered / (draws.shape[0] - 1)

    # The band covariance is the pushforward J_f H^+ J_f^T ...
    Jf = sister.prediction_jacobian(cloud)
    analytic = Jf @ sister.curvature.posterior_cov() @ Jf.T
    scale = analytic.diag().sqrt()
    relative = (empirical - analytic).abs() / scale.outer(scale)
    assert float(relative.max()) < 0.1

    # ... whose rank is the curvature rank, far below the number of query
    # points: pointwise-independent error bars could never do this.
    singular = torch.linalg.svdvals(analytic)
    numerical_rank = int((singular > 1e-12 * singular[0]).sum())
    assert numerical_rank <= sister.curvature.rank < cloud.shape[0]


def test_linear_and_nonlinear_draws_agree_on_the_tangent_adequate_subspace(
    small_fit, query_points
):
    """Where every retained direction is tangent-adequate, the two modes coincide."""
    model, _optimizer, X, Y, sigma = small_fit
    stiff = SisterModel.from_fit(model, X, Y, sigma, rcond=1e-8)
    assert not bool(stiff.tangent_adequacy(query_points)["flagged"].any())

    a = stiff.function_draws(query_points, n=25, mode="linear",
                             generator=torch.Generator().manual_seed(21))
    b = stiff.function_draws(query_points, n=25, mode="nonlinear",
                             generator=torch.Generator().manual_seed(21))
    assert float((a - b).abs().max() / a.std()) < 0.05


def test_nonlinear_draws_diverge_exactly_where_tangent_adequacy_flags(sister, query_points):
    """G_Model's near-gauge directions respond quadratically inside their own sigma.

    Raw *nonlinear* parameter pushes explode along them while the linearized
    function-space sister stays bounded.  This is why ``push``/``function_draws``
    default to ``mode="linear"``, and why ``tangent_adequacy`` exists: the
    flagged directions must be visible before an interval is quoted.
    """
    flagged = sister.tangent_adequacy(query_points)["flagged"]
    assert bool(flagged.any()), "fixture no longer exercises the inadequate-tangent path"

    a = sister.function_draws(query_points, n=25, mode="linear",
                              generator=torch.Generator().manual_seed(21))
    b = sister.function_draws(query_points, n=25, mode="nonlinear",
                              generator=torch.Generator().manual_seed(21))
    assert float((a - b).abs().max() / a.std()) > 1.0


def test_draw_flavor_is_honoured_by_param_draws(small_fit):
    model, _optimizer, X, Y, sigma = small_fit
    prior = weak_scale_prior(model)
    posterior = SisterModel.from_fit(model, X, Y, sigma, prior_precision=prior,
                                     flavor="posterior", rcond=1e-10)
    bootstrap = SisterModel.from_fit(model, X, Y, sigma, prior_precision=prior,
                                     flavor="bootstrap", rcond=1e-10)
    generator = torch.Generator().manual_seed(5)
    drawn = posterior.param_draws(2000, generator=generator)
    assert drawn.shape == (2000, posterior.curvature.n_params)

    # With a genuine prior the repeated-experiment spread is the shrunk one.
    x0 = torch.tensor([[0.7]], dtype=dtype)
    m = posterior.prediction_jacobian(x0).reshape(-1)
    assert bootstrap.scalar_std_from_gradient(m) < posterior.scalar_std_from_gradient(m)


@pytest.mark.parametrize("method", ["function_draws", "push"])
def test_unknown_draw_mode_is_rejected(sister, query_points, method):
    target = getattr(sister, method)
    argument = query_points if method == "function_draws" else (lambda predict: 0.0)
    with pytest.raises(ValueError, match="unknown mode"):
        target(argument, n=2, mode="quadratic")


# ----------------------------------------------------------------------
# Pushforward posteriors for derived quantities


def test_linear_push_reproduces_the_function_draws(sister, query_points):
    pushed = sister.push(lambda predict: predict(query_points).reshape(-1),
                         n=32, generator=torch.Generator().manual_seed(9))
    drawn = sister.function_draws(query_points, n=32, mode="linear",
                                  generator=torch.Generator().manual_seed(9))
    assert np.allclose(pushed, drawn.numpy(), rtol=1e-10, atol=1e-12)


def test_push_carries_the_full_nonlinearity_of_the_compression(sister):
    """Only theta -> f is linearized; the compression itself is not."""
    x0 = torch.tensor([[0.7]], dtype=dtype)
    generator = torch.Generator().manual_seed(4)
    squared = sister.push(lambda predict: predict(x0).reshape(-1)[0] ** 2,
                          n=4000, generator=generator)
    values = sister.push(lambda predict: predict(x0).reshape(-1)[0],
                         n=4000, generator=torch.Generator().manual_seed(4))
    assert np.allclose(squared, values**2, rtol=1e-10, atol=1e-14)
    # A squared quantity is skewed; a linear one is not.
    assert abs(float(np.mean((squared - squared.mean()) ** 3))) > 0.0


def test_nonlinear_push_matches_direct_model_evaluation(sister):
    x0 = torch.tensor([[0.4]], dtype=dtype)
    pushed = sister.push(lambda predict: predict(x0).reshape(-1)[0], n=16,
                         mode="nonlinear", generator=torch.Generator().manual_seed(6))
    draws = sister.param_draws(16, generator=torch.Generator().manual_seed(6))
    for index in range(16):
        with sister.perturbed(draws[index]) as predict:
            assert pushed[index] == pytest.approx(float(predict(x0).reshape(-1)[0]), rel=1e-12)


def test_interval_is_an_equal_tail_summary():
    median, low, high = interval(np.linspace(0.0, 1.0, 1001), level=0.68)
    assert median == pytest.approx(0.5, abs=1e-9)
    assert low == pytest.approx(0.16, abs=1e-2)
    assert high == pytest.approx(0.84, abs=1e-2)


# ----------------------------------------------------------------------
# One-solve scalar variance:  sigma_M^2 = m^T H^+ m


def test_one_solve_scalar_variance_matches_the_pushed_distribution(sister):
    x0 = torch.tensor([[0.7]], dtype=dtype)
    m = sister.prediction_jacobian(x0).reshape(-1)
    one_solve = sister.scalar_std_from_gradient(m)

    # The one-solve spectral route and the dense-covariance route agree to the
    # roundoff a 16-decade curvature spectrum allows; only the former forms no
    # dense covariance.
    analytic = float(m @ sister.curvature.posterior_cov() @ m) ** 0.5
    assert one_solve == pytest.approx(analytic, rel=1e-7)

    pushed = sister.push(lambda predict: predict(x0).reshape(-1)[0], n=20_000,
                         generator=torch.Generator().manual_seed(4))
    assert one_solve == pytest.approx(float(pushed.std()), rel=0.05)


def test_scalar_std_defaults_to_the_sister_flavor_and_accepts_an_override(small_fit):
    model, _optimizer, X, Y, sigma = small_fit
    prior = weak_scale_prior(model)
    bootstrap = SisterModel.from_fit(model, X, Y, sigma, prior_precision=prior,
                                     flavor="bootstrap", rcond=1e-10)
    x0 = torch.tensor([[0.7]], dtype=dtype)
    m = bootstrap.prediction_jacobian(x0).reshape(-1)
    assert bootstrap.scalar_std_from_gradient(m) == pytest.approx(
        float(bootstrap.curvature.scalar_variance(m, "bootstrap")) ** 0.5, rel=1e-12
    )
    assert bootstrap.scalar_std_from_gradient(m, flavor="posterior") == pytest.approx(
        float(bootstrap.curvature.scalar_variance(m, "posterior")) ** 0.5, rel=1e-12
    )


def test_weak_scale_prior_is_a_positive_ostp_diagonal(small_fit):
    model, _optimizer, _X, _Y, _sigma = small_fit
    prior = weak_scale_prior(model)
    expected = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert prior.numel() == expected
    assert prior.dtype is torch.float64
    assert bool((prior > 0.0).all())

    # It bounds the near-gauge directions the data leaves unresolved: H becomes
    # positive definite and more directions clear the relative eigencut.  (The
    # cut is relative, so a weak prior need not lift every direction above it.)
    plain = SisterModel.from_fit(model, _X, _Y, _sigma, rcond=1e-10)
    bounded = SisterModel.from_fit(model, _X, _Y, _sigma, prior_precision=prior, rcond=1e-10)
    assert plain.curvature.rank < plain.curvature.n_params
    assert bounded.curvature.rank > plain.curvature.rank
    assert float(bounded.curvature.evals_all.min()) > 0.0


# ----------------------------------------------------------------------
# Uncertainty eigenfunctions


def test_uncertainty_modes_reproduce_the_band_covariance(sister, query_points):
    s, Psi = sister.uncertainty_modes(query_points)
    Jf = sister.prediction_jacobian(query_points)
    reconstructed = Psi @ torch.diag(s**2) @ Psi.T

    # Against the transport factor the identity is exact to machine precision.
    transported = Jf @ sister.curvature.parameter_factor("posterior")
    assert torch.allclose(reconstructed, transported @ transported.T,
                          rtol=1e-12, atol=1e-15 * float(reconstructed.abs().max()))

    # Against the dense covariance it holds to that route's own cancellation
    # error, which a 16-decade eigenvalue spread puts near 1e-8 relative.
    expected = Jf @ sister.curvature.posterior_cov() @ Jf.T
    assert torch.allclose(reconstructed, expected,
                          rtol=1e-6, atol=1e-7 * float(expected.abs().max()))

    assert torch.allclose(Psi.T @ Psi, torch.eye(Psi.shape[1], dtype=dtype), atol=1e-10)
    assert bool((s[:-1] >= s[1:]).all())


def test_diagonal_metric_gives_metric_orthonormal_modes(sister, query_points):
    weights = torch.linspace(0.5, 2.0, query_points.shape[0], dtype=dtype)
    s, Psi = sister.uncertainty_modes(query_points, metric=weights)
    gram = Psi.T @ (weights.unsqueeze(1) * Psi)
    assert torch.allclose(gram, torch.eye(Psi.shape[1], dtype=dtype), atol=1e-9)
    # The metric reweights the spectrum but not the spanned subspace.
    _s_plain, Psi_plain = sister.uncertainty_modes(query_points)
    projector = Psi @ torch.linalg.pinv(Psi)
    assert torch.allclose(projector @ Psi_plain, Psi_plain, atol=1e-8)


def test_dense_metric_is_accepted_and_matches_its_cholesky_factor(sister, query_points):
    b = query_points.shape[0]
    root = torch.linspace(0.8, 1.4, b, dtype=dtype)
    W = torch.diag(root) + 0.05 * torch.ones(b, b, dtype=dtype)
    W = 0.5 * (W + W.T)
    s, Psi = sister.uncertainty_modes(query_points, metric=W)
    assert torch.allclose(Psi.T @ W @ Psi, torch.eye(Psi.shape[1], dtype=dtype), atol=1e-8)
    transported = sister.prediction_jacobian(query_points) @ \
        sister.curvature.parameter_factor("posterior")
    assert torch.allclose(Psi @ torch.diag(s**2) @ Psi.T, transported @ transported.T,
                          rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("metric,match", [
    (torch.ones(3, dtype=dtype), "row weights"),
    (torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=dtype),
     "strictly positive"),
    (torch.full((9,), float("nan"), dtype=dtype), "finite"),
    (torch.zeros((3, 4), dtype=dtype), "shape"),
    (torch.ones((9, 9, 9), dtype=dtype), "row-weight vector or a dense matrix"),
])
def test_uncertainty_mode_metric_is_validated(sister, query_points, metric, match):
    with pytest.raises(ValueError, match=match):
        sister.uncertainty_modes(query_points, metric=metric)


def test_asymmetric_and_indefinite_dense_metrics_are_rejected(sister, query_points):
    b = query_points.shape[0]
    asymmetric = torch.eye(b, dtype=dtype)
    asymmetric[0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        sister.uncertainty_modes(query_points, metric=asymmetric)
    indefinite = torch.eye(b, dtype=dtype)
    indefinite[0, 0] = -1.0
    with pytest.raises(ValueError, match="positive definite"):
        sister.uncertainty_modes(query_points, metric=indefinite)


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_n_modes_is_validated(sister, query_points, bad):
    with pytest.raises(ValueError, match="n_modes"):
        sister.uncertainty_modes(query_points, n_modes=bad)


def test_returned_tangents_generate_the_modes_at_new_points(sister, query_points):
    s, Psi, tangents = sister.uncertainty_modes(query_points, return_tangents=True)
    assert tangents.shape == (sister.curvature.n_params, s.numel())
    assert torch.allclose(sister.evaluate_tangent_modes(query_points, tangents),
                          Psi * s.unsqueeze(0), rtol=1e-8, atol=1e-14)

    # The same tangents are what makes the modes *continuous*: they evaluate
    # at points the anchor cloud never saw, values and input gradients alike.
    fresh = torch.linspace(-1.2, 1.2, 5, dtype=dtype).unsqueeze(1)
    assert sister.evaluate_tangent_modes(fresh, tangents).shape == (5, s.numel())
    assert sister.evaluate_tangent_modes(fresh, tangents, input_gradient=True).shape == (
        5, s.numel()
    )
    with pytest.raises(ValueError, match="tangents must have shape"):
        sister.evaluate_tangent_modes(fresh, tangents.T)


def test_effective_dimension_is_bounded_by_the_rank_and_grows_with_resolution(
    sister, query_points
):
    coarse = sister.effective_dimension(query_points, 0.5)
    fine = sister.effective_dimension(query_points, 1e-9)
    assert 0 < coarse <= fine <= sister.curvature.rank


@pytest.mark.parametrize("bad", [-0.1, 1.0, float("nan")])
def test_effective_dimension_validates_epsilon(sister, query_points, bad):
    with pytest.raises(ValueError, match="epsilon"):
        sister.effective_dimension(query_points, bad)


def test_zero_transport_leaves_no_modes(sister, query_points):
    """A fully truncated curvature transports nothing; the API must say so."""
    from nestynet.stat import Curvature

    silent = SisterModel(sister.model,
                         Curvature(sister.curvature.J, rcond=float("inf")),
                         sister.theta_tsop_hat)
    s, Psi = silent.uncertainty_modes(query_points)
    assert s.numel() == 0 and Psi.shape[1] == 0
    assert silent.effective_dimension(query_points) == 0


# ----------------------------------------------------------------------
# Measurement transport and its adjoint


def test_transport_and_adjoint_are_a_dot_product_pair(sister, query_points):
    delta = torch.randn(sister.curvature.n_residuals, dtype=dtype,
                        generator=torch.Generator().manual_seed(2))
    cotangent = torch.randn(query_points.shape[0], dtype=dtype,
                            generator=torch.Generator().manual_seed(3))
    forward = float(cotangent @ sister.transport_measurement_perturbation(query_points, delta))
    adjoint = float(sister.transport_adjoint(query_points, cotangent) @ delta)
    assert forward == pytest.approx(adjoint, rel=1e-9, abs=1e-12)

    with pytest.raises(ValueError, match="function_cotangent"):
        sister.transport_adjoint(query_points, cotangent[:2])


def test_transport_matches_a_first_order_reprediction(sister, query_points):
    delta = torch.zeros(sister.curvature.n_residuals, dtype=dtype)
    delta[10] = 1.0
    response = sister.transport_measurement_perturbation(query_points, delta)
    dtheta = sister.curvature.parameter_response_to_data(delta)
    assert torch.allclose(response, sister.prediction_jacobian(query_points) @ dtheta,
                          rtol=1e-10, atol=1e-14)


# ----------------------------------------------------------------------
# Tangent adequacy


def test_tangent_adequacy_reports_one_entry_per_retained_direction(sister, query_points):
    report = sister.tangent_adequacy(query_points)
    rank = sister.curvature.rank
    for key in ("lambda", "sigma", "lin", "quad", "chi", "material", "adequate", "flagged"):
        assert report[key].numel() == rank, key
    assert torch.allclose(report["sigma"], report["lambda"].pow(-0.5), rtol=1e-12)
    assert bool((report["adequate"] ^ report["flagged"]).all())
    assert bool((report["flagged"] <= report["material"]).all())


def test_tangent_adequacy_effect_floor_declassifies_negligible_directions(
    sister, query_points
):
    lenient = sister.tangent_adequacy(query_points, effect_atol=1e30)
    assert not bool(lenient["material"].any())
    assert not bool(lenient["flagged"].any())


@pytest.mark.parametrize("kwargs,match", [
    ({"chi_min": 0.0}, "chi_min"),
    ({"chi_min": float("nan")}, "chi_min"),
    ({"effect_atol": -1.0}, "effect_atol"),
])
def test_tangent_adequacy_validates_its_thresholds(sister, query_points, kwargs, match):
    with pytest.raises(ValueError, match=match):
        sister.tangent_adequacy(query_points, **kwargs)
