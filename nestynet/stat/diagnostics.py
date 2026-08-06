# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Sampling-uncertainty and structural-mixture diagnostics."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

__all__ = [
    "MixtureMoments",
    "WidthRatioInterval",
    "bootstrap_width_ratio_interval",
    "mixture_moments",
    "normalized_log_weights",
]


@dataclass(frozen=True)
class MixtureMoments:
    """Mean and law-of-total-variance decomposition of a finite mixture."""

    mean: np.ndarray
    within_variance: np.ndarray
    between_variance: np.ndarray
    total_variance: np.ndarray


@dataclass(frozen=True)
class WidthRatioInterval:
    """Bootstrap interval for a refit/reference standard-deviation ratio."""

    estimate: float
    low: float
    high: float
    level: float
    n_refits: int
    n_resamples: int


def normalized_log_weights(log_scores, *, log_prior=None) -> np.ndarray:
    """Normalize finite log scores, optionally including model log priors."""
    scores = np.asarray(log_scores, dtype=float)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("log_scores must be a non-empty one-dimensional array")
    if not np.isfinite(scores).all():
        raise ValueError("log_scores must be finite")
    if log_prior is not None:
        prior = np.asarray(log_prior, dtype=float)
        if prior.shape != scores.shape or not np.isfinite(prior).all():
            raise ValueError("log_prior must be finite and match log_scores")
        scores = scores + prior
    shifted = scores - scores.max()
    weights = np.exp(shifted)
    return weights / weights.sum()


def mixture_moments(component_means, component_variances, weights) -> MixtureMoments:
    """Apply the law of total variance along the leading component axis."""
    means = np.asarray(component_means, dtype=float)
    variances = np.asarray(component_variances, dtype=float)
    probabilities = np.asarray(weights, dtype=float)
    if means.ndim < 1 or means.shape[0] == 0:
        raise ValueError("component_means must have a non-empty component axis")
    if variances.shape != means.shape:
        raise ValueError("component_variances must match component_means")
    if probabilities.ndim != 1 or probabilities.size != means.shape[0]:
        raise ValueError("weights must match the component axis")
    if not np.isfinite(means).all() or not np.isfinite(variances).all():
        raise ValueError("component moments must be finite")
    if not np.isfinite(probabilities).all() or (probabilities < 0.0).any():
        raise ValueError("weights must be finite and non-negative")
    if (variances < 0.0).any():
        raise ValueError("component variances must be non-negative")
    total_weight = probabilities.sum()
    if not total_weight > 0.0:
        raise ValueError("at least one weight must be positive")
    probabilities = probabilities / total_weight
    mean = np.tensordot(probabilities, means, axes=(0, 0))
    within = np.tensordot(probabilities, variances, axes=(0, 0))
    centered = means - mean[None, ...]
    between = np.tensordot(probabilities, np.square(centered), axes=(0, 0))
    return MixtureMoments(
        mean=np.asarray(mean),
        within_variance=np.asarray(within),
        between_variance=np.asarray(between),
        total_variance=np.asarray(within + between),
    )


def bootstrap_width_ratio_interval(refit_samples, reference_std, *, mask=None,
                                   n_resamples: int = 10_000, level: float = 0.95,
                                   rng=None) -> WidthRatioInterval:
    """Estimate uncertainty on a median profile-width ratio.

    ``refit_samples`` has refits on its first axis and arbitrary profile axes
    thereafter. A one-dimensional input is a scalar deliverable. Whole refit
    profiles are resampled, preserving correlations across query locations.
    For each resample the sample standard deviation (``ddof=1``) is divided by
    ``reference_std`` and summarized by the median over selected profile
    entries. The interval does not include Monte Carlo error in the reference.
    """
    samples = np.asarray(refit_samples, dtype=float)
    if samples.ndim == 0:
        raise ValueError("refit_samples must have a refit axis")
    if samples.ndim == 1:
        samples = samples[:, None]
    else:
        samples = samples.reshape(samples.shape[0], -1)
    n_refits = int(samples.shape[0])
    if n_refits < 3:
        raise ValueError("at least three refits are required")
    if samples.shape[1] == 0:
        raise ValueError("refit_samples must contain at least one profile entry")
    if not np.isfinite(samples).all():
        raise ValueError("refit_samples must be finite")

    reference = np.asarray(reference_std, dtype=float).reshape(-1)
    if reference.size == 1:
        reference = np.full(samples.shape[1], float(reference[0]))
    if reference.size != samples.shape[1]:
        raise ValueError(
            f"reference_std has {reference.size} entries; expected {samples.shape[1]}"
        )
    if not np.isfinite(reference).all() or not (reference > 0.0).all():
        raise ValueError("reference_std entries must be finite and positive")

    if mask is None:
        selected = np.ones(samples.shape[1], dtype=bool)
    else:
        selected = np.asarray(mask, dtype=bool).reshape(-1)
        if selected.size != samples.shape[1]:
            raise ValueError(f"mask has {selected.size} entries; expected {samples.shape[1]}")
        if not selected.any():
            raise ValueError("mask must select at least one profile entry")

    if isinstance(n_resamples, bool):
        raise ValueError("n_resamples must be a positive integer")
    try:
        n_resamples = operator.index(n_resamples)
    except TypeError as exc:
        raise ValueError("n_resamples must be a positive integer") from exc
    if n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    level = float(level)
    if not np.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("level must be finite and satisfy 0 < level < 1")

    denom = reference[selected]

    def summarize(block):
        widths = block.std(axis=1, ddof=1)[:, selected]
        return np.median(widths / denom[None, :], axis=1)

    estimate = float(np.median(samples.std(axis=0, ddof=1)[selected] / denom))
    generator = np.random.default_rng(rng)
    values = np.empty(n_resamples, dtype=float)
    chunk = 512
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        indices = generator.integers(0, n_refits, size=(stop - start, n_refits))
        values[start:stop] = summarize(samples[indices])
    tail = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return WidthRatioInterval(
        estimate=estimate, low=float(low), high=float(high), level=level,
        n_refits=n_refits, n_resamples=n_resamples,
    )
