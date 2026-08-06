# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import torch

from nestynet.nets.t_model import T_Model


def _make_t_model():
    model = T_Model(1, 2, 2, 1.0, torch.float64, torch.device("cpu"), seg_width=1)
    weights = torch.tensor([0.35, 0.65], dtype=torch.float64)
    centers = torch.tensor([[0.2, -0.4], [1.1, 0.7]], dtype=torch.float64)
    scales = torch.tensor(
        [
            [[0.75, 0.18], [0.18, 0.42]],
            [[1.25, -0.25], [-0.25, 0.65]],
        ],
        dtype=torch.float64,
    )
    nu = torch.tensor([3.5, 8.0], dtype=torch.float64)
    model._set_t_mixture_from_components(weights, centers, scales, nu)
    return model


def _univariate_t_pdf(x, mean, scale, nu):
    q = (x - mean).square() / scale
    logp = (
        torch.lgamma(0.5 * (nu + 1.0))
        - torch.lgamma(0.5 * nu)
        - 0.5 * (torch.log(nu) + math.log(math.pi))
        - 0.5 * torch.log(scale)
        - 0.5 * (nu + 1.0) * torch.log1p(q / nu)
    )
    return torch.exp(logp)


def test_t_model_project_linear_matches_univariate_marginal():
    model = _make_t_model()
    projected = model.project_linear(torch.tensor([1.0, -0.25], dtype=torch.float64), offset=0.3)
    alpha, b, _, sigma, nu = model._segment_scale_matrices()
    x = torch.linspace(-2.0, 3.0, 11, dtype=torch.float64).reshape(-1, 1)
    manual = torch.zeros_like(x[:, 0])
    L = torch.tensor([1.0, -0.25], dtype=torch.float64)
    for s in range(model.num_segments):
        mean = L @ b[s] + 0.3
        scale = L @ sigma[s] @ L
        manual = manual + alpha[s] * _univariate_t_pdf(x[:, 0], mean, scale, nu[s])
    assert torch.allclose(projected(x)[:, 0], manual, atol=1e-11, rtol=1e-11)


def test_t_model_project_linear_large_nu_stays_finite():
    model = T_Model(1, 3, 2, 1.0, torch.float64, torch.device("cpu"), seg_width=1)
    weights = torch.tensor([0.4, 0.6], dtype=torch.float64)
    centers = torch.tensor([[0.0, 0.1, -0.2], [0.3, -0.1, 0.25]], dtype=torch.float64)
    scales = torch.tensor(
        [
            [[0.28, 0.03, 0.01], [0.03, 0.22, -0.02], [0.01, -0.02, 0.05]],
            [[0.35, -0.04, 0.02], [-0.04, 0.25, 0.01], [0.02, 0.01, 0.08]],
        ],
        dtype=torch.float64,
    )
    nu = torch.tensor([5.0e4, 7.5e4], dtype=torch.float64)
    model._set_t_mixture_from_components(weights, centers, scales, nu)

    projected = model.project_linear(torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
    x = torch.linspace(-1.0, 1.0, 21, dtype=torch.float64).reshape(-1, 1)
    values = projected(x)

    assert torch.isfinite(values).all()
    assert (values > 0.0).all()


def test_t_model_condition_linear_matches_closed_form_single_component():
    model = T_Model(1, 2, 1, 1.0, torch.float64, torch.device("cpu"), seg_width=1)
    weight = torch.ones(1, dtype=torch.float64)
    center = torch.tensor([[0.4, -0.2]], dtype=torch.float64)
    scale = torch.tensor([[[0.9, 0.3], [0.3, 0.7]]], dtype=torch.float64)
    nu = torch.tensor([5.0], dtype=torch.float64)
    model._set_t_mixture_from_components(weight, center, scale, nu)

    observed = torch.tensor([0.25], dtype=torch.float64)
    conditioned = model.condition_linear(
        L_obs=torch.tensor([0.0, 1.0], dtype=torch.float64),
        y_obs=observed,
        L_query=torch.tensor([1.0, 0.0], dtype=torch.float64),
    )
    delta = (observed[0] - center[0, 1]).square() / scale[0, 1, 1]
    mean = center[0, 0] + scale[0, 0, 1] / scale[0, 1, 1] * (observed[0] - center[0, 1])
    cond_scale = ((nu[0] + delta) / (nu[0] + 1.0)) * (scale[0, 0, 0] - scale[0, 0, 1].square() / scale[0, 1, 1])
    cond_nu = nu[0] + 1.0

    x = torch.linspace(-2.0, 2.0, 13, dtype=torch.float64).reshape(-1, 1)
    manual = _univariate_t_pdf(x[:, 0], mean, cond_scale, cond_nu)
    assert torch.allclose(conditioned(x)[:, 0], manual, atol=1e-11, rtol=1e-11)


def test_t_model_to_gaussian_scale_mixture_approximates_density():
    model = _make_t_model()
    gaussian, meta = model.to_gaussian_scale_mixture(n_quad=48, return_metadata=True)
    assert gaussian.num_segments == len(meta["source_segments"])
    assert set(meta["source_segments"]) == {0, 1}
    x = torch.tensor(
        [[-1.0, -0.5], [0.0, 0.0], [0.7, 0.4], [1.5, 1.0], [2.5, -1.5]],
        dtype=torch.float64,
    )
    t_val = model(x)
    g_val = gaussian(x)
    assert torch.allclose(g_val, t_val, atol=2.0e-5, rtol=2.0e-4)


def test_t_model_anneal_nu_preserve_scale_and_core_invariants():
    model = _make_t_model()
    _, _, _, sigma_before, _ = model._segment_scale_matrices()
    model.anneal_nu(20.0, preserve="scale")
    _, _, _, sigma_after, nu_after = model._segment_scale_matrices()
    assert torch.allclose(sigma_after, sigma_before, atol=1e-12, rtol=1e-12)
    assert torch.allclose(nu_after, torch.full_like(nu_after, 20.0))

    model = _make_t_model()
    _, _, A_before, _, nu_before = model._segment_scale_matrices()
    omega_before = torch.einsum("sik,skj->sij", A_before, A_before.transpose(-1, -2))
    core_before = ((nu_before + model.Nx_size) / nu_before).reshape(-1, 1, 1) * omega_before
    model.anneal_nu(30.0, preserve="core")
    _, _, A_after, _, nu_after = model._segment_scale_matrices()
    omega_after = torch.einsum("sik,skj->sij", A_after, A_after.transpose(-1, -2))
    core_after = ((nu_after + model.Nx_size) / nu_after).reshape(-1, 1, 1) * omega_after
    assert torch.allclose(core_after, core_before, atol=1e-12, rtol=1e-12)
