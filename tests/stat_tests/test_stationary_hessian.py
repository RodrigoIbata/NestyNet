# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Exact stationary-point curvature: the small-P audit of the Gauss-Newton drop.

The production sister uses Gauss-Newton curvature because it is positive
semidefinite and matrix-free.  ``exact_stationary_hessian`` differentiates the
complete standardized least-squares objective instead, so the omitted
residual-curvature term becomes measurable.  It is a dense diagnostic, not a
production replacement -- and it is returned in OSTP order, like everything
else the sister consumes.
"""

from __future__ import annotations

import math

import pytest
import torch

from nestynet.adaptors.param_order import tsop_to_ostp
from nestynet.stat import (
    Curvature,
    RetainedSymmetricInverse,
    SisterModel,
    exact_stationary_hessian,
)

DTYPE = torch.float64


class _Quadratic(torch.nn.Module):
    """f(x) = w0 * x + w1 * x^2, with a deliberately nonlinear-in-theta term."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([0.7, -0.2], dtype=DTYPE))

    def forward(self, x):
        return (self.w[0] * x + self.w[1] * x.square() * self.w[0]).reshape(-1, 1)


# ----------------------------------------------------------------------


def test_matches_an_independently_differentiated_objective():
    model = _Quadratic()
    X = torch.linspace(-1.0, 1.0, 9, dtype=DTYPE).unsqueeze(1)
    Y = torch.linspace(0.1, 0.9, 9, dtype=DTYPE).unsqueeze(1)
    sigma = torch.full_like(Y, 0.4)

    def objective(w):
        prediction = (w[0] * X + w[1] * X.square() * w[0]).reshape(-1, 1)
        return 0.5 * ((Y - prediction) / sigma).reshape(-1).square().sum()

    expected = torch.autograd.functional.hessian(objective, model.w.detach().clone())
    actual = exact_stationary_hessian(model, X, Y, sigma)
    assert actual.shape == (2, 2)
    assert torch.allclose(actual, expected, rtol=1e-10, atol=1e-12)
    assert torch.allclose(actual, actual.T, rtol=0.0, atol=0.0)


def test_sigma_of_one_matches_the_unweighted_objective():
    model = _Quadratic()
    X = torch.linspace(-1.0, 1.0, 7, dtype=DTYPE).unsqueeze(1)
    Y = torch.zeros_like(X)
    assert torch.allclose(exact_stationary_hessian(model, X, Y),
                          exact_stationary_hessian(model, X, Y, torch.ones_like(Y)),
                          rtol=1e-12, atol=1e-14)


def test_a_fixed_quadratic_prior_is_added_in_ostp_order():
    model = _Quadratic()
    X = torch.linspace(-1.0, 1.0, 7, dtype=DTYPE).unsqueeze(1)
    Y = torch.zeros_like(X)
    plain = exact_stationary_hessian(model, X, Y)
    prior = torch.tensor([3.0, 5.0], dtype=DTYPE)
    assert torch.allclose(exact_stationary_hessian(model, X, Y, prior_precision=prior) - plain,
                          torch.diag(prior), rtol=1e-12, atol=1e-14)
    assert torch.allclose(exact_stationary_hessian(model, X, Y, prior_precision=2.0) - plain,
                          2.0 * torch.eye(2, dtype=DTYPE), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("bad", [torch.zeros(3, dtype=DTYPE), torch.zeros((3, 3), dtype=DTYPE)])
def test_prior_shape_is_validated(bad):
    model = _Quadratic()
    X = torch.linspace(-1.0, 1.0, 5, dtype=DTYPE).unsqueeze(1)
    with pytest.raises(ValueError):
        exact_stationary_hessian(model, X, torch.zeros_like(X), prior_precision=bad)


def test_sigma_must_be_finite_positive_and_the_right_size():
    model = _Quadratic()
    X = torch.linspace(-1.0, 1.0, 5, dtype=DTYPE).unsqueeze(1)
    Y = torch.zeros_like(X)
    with pytest.raises(ValueError, match="sigma has"):
        exact_stationary_hessian(model, X, Y, torch.ones(3, dtype=DTYPE))
    with pytest.raises(ValueError, match="finite and positive"):
        exact_stationary_hessian(model, X, Y, torch.zeros_like(Y))


def test_a_model_without_trainable_parameters_is_rejected():
    model = _Quadratic()
    model.w.requires_grad_(False)
    X = torch.linspace(-1.0, 1.0, 5, dtype=DTYPE).unsqueeze(1)
    with pytest.raises(ValueError, match="no trainable parameters"):
        exact_stationary_hessian(model, X, torch.zeros_like(X))


# ----------------------------------------------------------------------
# On a real NestyNet fit: ordering, and the size of the Gauss-Newton drop


def test_uses_the_adaptor_parameter_order_on_a_nestynet_model(small_fit):
    """The returned Hessian is OSTP, matching Curvature's columns.

    Verified by permuting an independently computed TSOP Hessian with the
    model's own global map -- if the permutation were skipped, the two would
    disagree on any model whose orders differ.
    """
    model, _optimizer, X, Y, sigma = small_fit
    actual = exact_stationary_hessian(model, X, Y, sigma)

    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    pieces, offsets, start = [], [], 0
    for name, parameter in named:
        stop = start + parameter.numel()
        offsets.append((name, parameter, slice(start, stop)))
        pieces.append(parameter.detach().reshape(-1))
        start = stop
    theta = torch.cat(pieces)

    def objective(flat):
        from torch.func import functional_call
        replacements = {
            name: flat[piece].reshape_as(parameter) for name, parameter, piece in offsets
        }
        prediction = functional_call(model, replacements, (X,), strict=False)
        return 0.5 * ((Y - prediction) / sigma).reshape(-1).square().sum()

    H_tsop = torch.autograd.functional.hessian(objective, theta.clone())
    order = tsop_to_ostp(torch.arange(start, dtype=torch.long), model.base_model)
    expected = H_tsop.index_select(0, order).index_select(1, order)
    expected = 0.5 * (expected + expected.T)
    assert torch.allclose(actual, expected, rtol=1e-8,
                          atol=1e-8 * float(expected.abs().max()))


def test_gauss_newton_drop_is_small_at_a_converged_optimum(small_fit):
    """The omitted residual-curvature term is what this audit measures."""
    model, _optimizer, X, Y, sigma = small_fit
    exact = exact_stationary_hessian(model, X, Y, sigma)
    gauss_newton = SisterModel.from_fit(model, X, Y, sigma, rcond=1e-10).curvature.H
    assert exact.shape == gauss_newton.shape
    drop = float((exact - gauss_newton).norm() / gauss_newton.norm())
    assert drop < 1e-4, f"unexpectedly large Gauss-Newton drop: {drop:.3e}"


# ----------------------------------------------------------------------
# RetainedSymmetricInverse


def test_retained_inverse_keeps_significant_negative_modes():
    """Away from a minimum H_stat need not be PSD; rank is selected by magnitude."""
    H = torch.diag(torch.tensor([3.0, -2.0, 1e-14], dtype=DTYPE))
    retained = RetainedSymmetricInverse.from_hessian(H, rcond=1e-8)
    assert retained.rank == 2
    assert retained.n_negative == 1
    assert torch.allclose(retained.solve(torch.tensor([3.0, -2.0, 1.0], dtype=DTYPE)),
                          torch.tensor([1.0, 1.0, 0.0], dtype=DTYPE), atol=1e-12)


def test_retained_inverse_symmetrizes_and_handles_matrix_right_hand_sides():
    A = torch.tensor([[2.0, 0.5], [0.6, 3.0]], dtype=DTYPE)  # deliberately asymmetric
    retained = RetainedSymmetricInverse.from_hessian(A)
    assert torch.allclose(retained.H, 0.5 * (A + A.T), rtol=0.0, atol=0.0)
    B = torch.eye(2, dtype=DTYPE)
    assert torch.allclose(retained.solve(B), torch.linalg.inv(retained.H),
                          rtol=1e-10, atol=1e-12)


def test_retained_inverse_total_truncation_returns_zero():
    retained = RetainedSymmetricInverse.from_hessian(torch.eye(3, dtype=DTYPE),
                                                     rcond=math.inf)
    assert retained.rank == 0
    assert torch.equal(retained.solve(torch.ones(3, dtype=DTYPE)),
                       torch.zeros(3, dtype=DTYPE))


@pytest.mark.parametrize("rcond", [-1.0, float("nan")])
def test_retained_inverse_validates_the_cutoff(rcond):
    with pytest.raises(ValueError, match="rcond"):
        RetainedSymmetricInverse.from_hessian(torch.eye(2, dtype=DTYPE), rcond=rcond)


def test_retained_inverse_rejects_non_square_and_mismatched_shapes():
    with pytest.raises(ValueError, match="square"):
        RetainedSymmetricInverse.from_hessian(torch.zeros((2, 3), dtype=DTYPE))
    retained = RetainedSymmetricInverse.from_hessian(torch.eye(2, dtype=DTYPE))
    with pytest.raises(ValueError, match="leading dimension"):
        retained.solve(torch.ones(3, dtype=DTYPE))


def test_gauss_newton_and_exact_inverses_agree_where_the_drop_is_negligible(small_fit):
    """A cross-check that the two audits describe the same local geometry."""
    model, _optimizer, X, Y, sigma = small_fit
    exact = RetainedSymmetricInverse.from_hessian(
        exact_stationary_hessian(model, X, Y, sigma), rcond=1e-8
    )
    gauss_newton = Curvature(
        SisterModel.from_fit(model, X, Y, sigma, rcond=1e-8).curvature.J, rcond=1e-8
    )
    assert exact.rank == gauss_newton.rank
    assert exact.n_negative == 0

    m = torch.zeros(gauss_newton.n_params, dtype=DTYPE)
    m[0] = 1.0
    assert float(m @ exact.solve(m)) == pytest.approx(
        gauss_newton.scalar_variance(m), rel=1e-3
    )
