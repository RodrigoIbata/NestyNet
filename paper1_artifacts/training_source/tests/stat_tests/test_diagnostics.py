# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Sampling-uncertainty and structural-mixture diagnostics.

Pure numerics, no fit required.  These back the finite-mixture evidence audit
(a declared mixture over capacity and prior strength, not a total architecture
marginalization) and the refit-vs-reference width comparisons.
"""

from __future__ import annotations

import numpy as np
import pytest

from nestynet.stat import (
    MixtureMoments,
    WidthRatioInterval,
    bootstrap_width_ratio_interval,
    mixture_moments,
    normalized_log_weights,
)

# ----------------------------------------------------------------------
# normalized_log_weights


def test_log_weights_normalize_without_overflow():
    weights = normalized_log_weights(np.array([1000.0, 1000.0 + np.log(3.0)]))
    assert weights.sum() == pytest.approx(1.0, rel=1e-15)
    assert np.allclose(weights, [0.25, 0.75])


def test_log_weights_are_shift_invariant():
    scores = np.array([-3.0, 0.5, 2.25])
    assert np.allclose(normalized_log_weights(scores),
                       normalized_log_weights(scores + 512.0))


def test_log_prior_enters_additively_in_log_space():
    scores = np.array([0.0, 0.0])
    prior = np.array([0.0, np.log(3.0)])
    assert np.allclose(normalized_log_weights(scores, log_prior=prior), [0.25, 0.75])


@pytest.mark.parametrize("scores,prior", [
    (np.array([]), None),
    (np.array([[1.0, 2.0]]), None),
    (np.array([1.0, np.inf]), None),
    (np.array([1.0, 2.0]), np.array([1.0])),
    (np.array([1.0, 2.0]), np.array([np.nan, 0.0])),
])
def test_log_weights_reject_malformed_inputs(scores, prior):
    with pytest.raises(ValueError):
        normalized_log_weights(scores, log_prior=prior)


# ----------------------------------------------------------------------
# mixture_moments


def test_mixture_moments_apply_the_law_of_total_variance():
    means = np.array([[0.0, 1.0], [2.0, 1.0]])
    variances = np.array([[1.0, 4.0], [1.0, 4.0]])
    moments = mixture_moments(means, variances, np.array([0.5, 0.5]))

    assert isinstance(moments, MixtureMoments)
    assert np.allclose(moments.mean, [1.0, 1.0])
    assert np.allclose(moments.within_variance, [1.0, 4.0])
    assert np.allclose(moments.between_variance, [1.0, 0.0])   # only entry 0 disagrees
    assert np.allclose(moments.total_variance,
                       moments.within_variance + moments.between_variance)


def test_mixture_moments_normalize_the_weights():
    means = np.array([[0.0], [4.0]])
    variances = np.ones_like(means)
    unnormalized = mixture_moments(means, variances, np.array([3.0, 1.0]))
    normalized = mixture_moments(means, variances, np.array([0.75, 0.25]))
    assert np.allclose(unnormalized.mean, normalized.mean)
    assert np.allclose(unnormalized.total_variance, normalized.total_variance)


def test_mixture_moments_match_a_direct_sample_estimate():
    rng = np.random.default_rng(0)
    means = np.array([[-1.0], [2.0]])
    variances = np.array([[0.25], [1.0]])
    weights = np.array([0.3, 0.7])
    moments = mixture_moments(means, variances, weights)

    counts = rng.multinomial(400_000, weights)
    samples = np.concatenate([
        rng.normal(means[k, 0], np.sqrt(variances[k, 0]), size=counts[k])
        for k in range(2)
    ])
    assert samples.mean() == pytest.approx(float(moments.mean[0]), abs=0.02)
    assert samples.var() == pytest.approx(float(moments.total_variance[0]), rel=0.02)


@pytest.mark.parametrize("means,variances,weights", [
    (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)),
    (np.zeros((2, 2)), np.zeros((3, 2)), np.ones(2)),          # shape mismatch
    (np.zeros((2, 2)), np.zeros((2, 2)), np.ones(3)),          # weight mismatch
    (np.zeros((2, 2)), -np.ones((2, 2)), np.ones(2)),          # negative variance
    (np.zeros((2, 2)), np.zeros((2, 2)), np.array([-1.0, 1.0])),
    (np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2)),         # no positive weight
    (np.full((2, 2), np.nan), np.zeros((2, 2)), np.ones(2)),
])
def test_mixture_moments_reject_malformed_inputs(means, variances, weights):
    with pytest.raises(ValueError):
        mixture_moments(means, variances, weights)


# ----------------------------------------------------------------------
# bootstrap_width_ratio_interval


def test_width_ratio_brackets_its_own_point_estimate():
    rng = np.random.default_rng(0)
    samples = rng.normal(scale=2.0, size=(60, 5))
    result = bootstrap_width_ratio_interval(samples, 2.0, rng=0)

    assert isinstance(result, WidthRatioInterval)
    assert result.n_refits == 60 and result.n_resamples == 10_000
    assert result.level == 0.95
    assert result.low <= result.estimate <= result.high
    assert result.estimate == pytest.approx(1.0, abs=0.25)


def test_width_ratio_resamples_whole_refit_profiles():
    """Correlations across query locations must survive the resampling."""
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(40, 1))
    samples = np.repeat(shared, 6, axis=1)  # perfectly correlated columns
    result = bootstrap_width_ratio_interval(samples, float(shared.std(ddof=1)), rng=0)
    assert result.estimate == pytest.approx(1.0, rel=1e-12)
    assert result.low == pytest.approx(result.high, rel=0.5)


def test_width_ratio_is_deterministic_given_a_seed():
    samples = np.linspace(-1.0, 1.0, 12)
    first = bootstrap_width_ratio_interval(samples, 1.0, n_resamples=256, rng=7)
    second = bootstrap_width_ratio_interval(samples, 1.0, n_resamples=256, rng=7)
    assert (first.estimate, first.low, first.high) == (second.estimate, second.low, second.high)


def test_width_ratio_mask_selects_profile_entries():
    rng = np.random.default_rng(2)
    samples = np.concatenate([rng.normal(scale=1.0, size=(40, 3)),
                              rng.normal(scale=10.0, size=(40, 3))], axis=1)
    mask = np.array([True, True, True, False, False, False])
    narrow = bootstrap_width_ratio_interval(samples, 1.0, mask=mask, rng=0)
    everything = bootstrap_width_ratio_interval(samples, 1.0, rng=0)
    assert narrow.estimate < everything.estimate


def test_width_ratio_accepts_a_per_entry_reference():
    rng = np.random.default_rng(3)
    samples = rng.normal(scale=3.0, size=(50, 4))
    reference = np.full(4, 3.0)
    per_entry = bootstrap_width_ratio_interval(samples, reference, rng=0)
    scalar = bootstrap_width_ratio_interval(samples, 3.0, rng=0)
    assert per_entry.estimate == pytest.approx(scalar.estimate, rel=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"refit_samples": np.zeros((2, 3))},                      # fewer than three refits
    {"refit_samples": np.zeros((5, 0))},                      # empty profile
    {"refit_samples": np.full((5, 2), np.nan)},
    {"refit_samples": np.zeros((5, 2)), "reference_std": 0.0},
    {"refit_samples": np.zeros((5, 2)), "reference_std": np.array([1.0, 1.0, 1.0])},
    {"refit_samples": np.zeros((5, 2)), "n_resamples": 0},
    {"refit_samples": np.zeros((5, 2)), "n_resamples": True},
    {"refit_samples": np.zeros((5, 2)), "level": 1.0},
    {"refit_samples": np.zeros((5, 2)), "mask": np.zeros(2, dtype=bool)},
    {"refit_samples": np.zeros((5, 2)), "mask": np.ones(3, dtype=bool)},
    {"refit_samples": np.float64(1.0)},                       # no refit axis
])
def test_width_ratio_rejects_malformed_inputs(kwargs):
    kwargs.setdefault("reference_std", 1.0)
    with pytest.raises(ValueError):
        bootstrap_width_ratio_interval(**kwargs)
