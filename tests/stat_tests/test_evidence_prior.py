# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Recovery of the persistent evidence prior from a fitted optimizer.

Paper I's evidence regularization is a genuine inferential prior: it enters
both the MAP objective and the posterior curvature, so the sister's
``H = J^T W J + P`` must carry it.  These tests check that the recovered P is
the right object, in the right (OSTP) order, and that it is load-bearing --
the over-capacity fixture's likelihood curvature alone is rank-deficient, and
only the prior makes the posterior exist.

Transient LM damping is never recovered here; see ``test_curvature.py``.
"""

from __future__ import annotations

import pytest
import torch

from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.stat import (
    SisterModel,
    evidence_conditioning_metadata,
    evidence_prior_gradient,
    evidence_prior_precision,
)


def _ostp_anchor(controller, model, template: torch.Tensor) -> torch.Tensor:
    """Assemble the prior anchor theta_0 in OSTP order (zero off the prior blocks)."""
    anchor = torch.zeros_like(template)
    for segment in controller._active_prior_segments():
        gmap = torch.as_tensor(controller.segment_maps[segment],
                               device=template.device).long()
        anchor[gmap] = controller.prior_center(int(segment)).to(template)
    return tsop_to_ostp(anchor, model.base_model)


# ----------------------------------------------------------------------


def test_recovered_precision_is_a_positive_ostp_diagonal(evidence_fit):
    model, optimizer, _X, _Y, _sigma = evidence_fit
    prior = evidence_prior_precision(optimizer, model)
    expected = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert prior.shape == (expected,)
    assert prior.dtype is torch.float64
    assert bool(torch.isfinite(prior).all())
    assert bool((prior > 0.0).all())


def test_the_prior_is_what_makes_the_posterior_exist(evidence_fit):
    """The over-capacity likelihood curvature is singular; H = J^T W J + P is not."""
    model, optimizer, X, Y, sigma = evidence_fit
    prior = evidence_prior_precision(optimizer, model)
    n_params = prior.numel()

    unregularized = SisterModel.from_fit(model, X, Y, sigma, rcond=1e-12)
    assert unregularized.curvature.rank < n_params

    regularized = SisterModel.from_fit(model, X, Y, sigma, prior_precision=prior,
                                       rcond=1e-12)
    assert regularized.curvature.rank == n_params
    draws = regularized.param_draws(200, generator=torch.Generator().manual_seed(0))
    assert bool(torch.isfinite(draws).all())

    # Regularizing can only narrow the posterior, never widen it.
    m = torch.ones(n_params, dtype=torch.float64)
    assert regularized.curvature.scalar_variance(m) < unregularized.curvature.scalar_variance(m)


def test_recovered_prior_lands_in_the_hessian_it_claims(evidence_fit):
    """P recovered in OSTP order is exactly what Curvature adds to J^T W J."""
    model, optimizer, X, Y, sigma = evidence_fit
    prior = evidence_prior_precision(optimizer, model)
    plain = SisterModel.from_fit(model, X, Y, sigma, rcond=1e-12).curvature
    with_prior = SisterModel.from_fit(model, X, Y, sigma, prior_precision=prior,
                                      rcond=1e-12).curvature
    assert torch.allclose(with_prior.H - plain.H, torch.diag(prior),
                          rtol=0.0, atol=1e-8 * float(prior.max()))


def test_prior_gradient_is_the_precision_times_the_displacement(evidence_fit):
    """grad = P (theta - theta_0), assembled from independently recovered pieces."""
    model, optimizer, _X, _Y, _sigma = evidence_fit
    controller = optimizer.evidence_controller
    prior = evidence_prior_precision(optimizer, model)
    theta_ostp = tsop_to_ostp(controller._current_theta_full().detach().to(prior),
                              model.base_model)
    anchor_ostp = _ostp_anchor(controller, model, controller._current_theta_full().to(prior))

    gradient = evidence_prior_gradient(optimizer, model)
    assert gradient.shape == prior.shape
    assert bool(torch.isfinite(gradient).all())
    assert torch.allclose(gradient, prior * (theta_ostp - anchor_ostp),
                          rtol=1e-10, atol=1e-10 * float(gradient.abs().max()))


def test_prior_gradient_vanishes_at_the_anchor(evidence_fit):
    """A quadratic prior centered on theta_0 exerts no force there."""
    model, optimizer, _X, _Y, _sigma = evidence_fit
    controller = optimizer.evidence_controller
    prior = evidence_prior_precision(optimizer, model)
    template = controller._current_theta_full().detach().to(prior)
    anchor_tsop = ostp_to_tsop(_ostp_anchor(controller, model, template), model.base_model)

    snapshot = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    try:
        offset = 0
        with torch.no_grad():
            for parameter in model.parameters():
                if not parameter.requires_grad:
                    continue
                n = parameter.numel()
                parameter.copy_(anchor_tsop[offset:offset + n].reshape_as(parameter))
                offset += n
        at_anchor = evidence_prior_gradient(optimizer, model)
    finally:
        with torch.no_grad():
            for parameter, saved in zip(
                (p for p in model.parameters() if p.requires_grad), snapshot
            ):
                parameter.copy_(saved)

    assert float(at_anchor.abs().max()) < 1e-8 * float(prior.max())


def test_patch_families_raise_rather_than_be_silently_dropped(evidence_fit, monkeypatch):
    """The residual-space patch precision Q is not reconstructed; say so loudly."""
    model, optimizer, _X, _Y, _sigma = evidence_fit
    controller = optimizer.evidence_controller
    monkeypatch.setattr(controller, "patch_operators", {"mean": object()})
    monkeypatch.setattr(controller, "patch_lambda", lambda family: 1.0)

    with pytest.raises(NotImplementedError, match="patch"):
        evidence_prior_precision(optimizer, model)
    with pytest.raises(NotImplementedError, match="patch"):
        evidence_prior_gradient(optimizer, model)

    # ...and the guard can be waived deliberately, never by accident.
    assert evidence_prior_precision(optimizer, model, require_no_patch=False).numel() > 0
    assert evidence_prior_gradient(optimizer, model, require_no_patch=False).numel() > 0


def test_recovery_refuses_an_optimizer_without_an_evidence_prior(small_fit):
    model, optimizer, _X, _Y, _sigma = small_fit
    for recover in (evidence_prior_precision, evidence_prior_gradient):
        with pytest.raises(ValueError, match="evidence_controller"):
            recover(optimizer, model)


# ----------------------------------------------------------------------
# Conditioning metadata


def test_conditioning_metadata_describes_an_evidence_fit(evidence_fit):
    model, optimizer, _X, _Y, _sigma = evidence_fit
    metadata = evidence_conditioning_metadata(optimizer)
    assert metadata["enabled"] is True
    assert metadata["prior_anchor_mode"] == "seed"
    assert metadata["prior_anchor_source"] == "deterministic_model_seed"
    assert metadata["prior_anchor_data_dependent"] is False
    assert metadata["accepted_steps"] > 0

    active = metadata["active_prior_segments"]
    assert active and set(metadata["segment_alphas"]) == set(active)
    assert all(alpha > 0.0 for alpha in metadata["segment_alphas"].values())
    assert set(active) <= set(metadata["all_prior_segments"])
    assert metadata["active_set_reduced"] == (
        len(active) < len(metadata["all_prior_segments"])
    )

    # Continuous alpha updates and discrete pruning are reported separately:
    # fixed alpha strengths do not imply a fixed active set.
    assert metadata["alpha_updates_enabled"] == (
        metadata["alpha_update_every_accepted"] > 0
    )
    assert metadata["pruning_observed"] is None

    import json
    json.dumps(metadata)  # plain data, suitable for a reproducibility record


def test_conditioning_metadata_reports_a_plain_fit_as_disabled(small_fit):
    _model, optimizer, _X, _Y, _sigma = small_fit
    assert evidence_conditioning_metadata(optimizer) == {"enabled": False}
    assert evidence_conditioning_metadata(object()) == {"enabled": False}
