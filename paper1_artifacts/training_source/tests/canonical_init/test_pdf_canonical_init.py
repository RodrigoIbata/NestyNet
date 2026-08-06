# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import torch

from nestynet.nets.p_model import P_Model
from nestynet.nets.radial_mixture_base import EllipsoidalBump_Model
from nestynet.nets.t_model import T_Model


def _grid_2d(n=17, box_half=4.0):
    dx = 2.0 * box_half / n
    xs = torch.linspace(-box_half + 0.5 * dx, box_half - 0.5 * dx, n, dtype=torch.float64)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    x = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
    w = torch.full((x.shape[0], 1), dx * dx, dtype=torch.float64)
    return x, w


def _gaussian_density(x):
    mu = torch.tensor([0.45, -0.30], dtype=torch.float64)
    cov = torch.tensor([[0.75, 0.22], [0.22, 0.42]], dtype=torch.float64)
    inv = torch.linalg.inv(cov)
    xc = x - mu.reshape(1, 2)
    q = torch.einsum("bi,ij,bj->b", xc, inv, xc)
    norm = 1.0 / (2.0 * math.pi * torch.sqrt(torch.linalg.det(cov)))
    return (norm * torch.exp(-0.5 * q)).reshape(-1, 1)


def _assert_canonical_init_is_safe_and_useful(model):
    x, w = _grid_2d()
    y = _gaussian_density(x)
    info = model.canonical_init_pdf_greedy(
        x,
        y,
        sample_weight=w,
        alpha_floor=1.0e-10,
        collect_metrics=True,
    )
    metrics = info["_canonical_pdf_metrics"]
    assert metrics["objective_post"] < metrics["objective_pre"]
    assert len(metrics["segments"]) == model.num_segments

    pred = model(x)
    assert torch.all(torch.isfinite(pred))
    assert torch.all(pred >= 0.0)

    alpha = model._canonical_pdf_alpha_vector()
    assert torch.all(alpha > 0.0)
    assert torch.allclose(alpha.sum(), torch.ones((), dtype=torch.float64), atol=1.0e-12)

    _, _, _, K_list = model.get_parameters()
    tri = torch.tril_indices(model.Nx_size, model.Nx_size, 0)
    for K in K_list:
        A = torch.zeros(model.Nx_size, model.Nx_size, dtype=torch.float64)
        A[tri[0], tri[1]] = K.reshape(-1)[: tri.shape[1]]
        assert torch.all(A.diagonal() > 0.0)


def test_p_model_pdf_canonical_init_improves_weighted_objective():
    torch.manual_seed(11)
    model = P_Model(1, 2, 5, 1.0, torch.float64, torch.device("cpu"), seg_width=1)
    _assert_canonical_init_is_safe_and_useful(model)


def test_t_model_pdf_canonical_init_improves_weighted_objective():
    torch.manual_seed(12)
    model = T_Model(1, 2, 5, 1.0, torch.float64, torch.device("cpu"), seg_width=1)
    _assert_canonical_init_is_safe_and_useful(model)


def test_ellipsoidal_bump_pdf_canonical_init_improves_weighted_objective():
    torch.manual_seed(13)
    model = EllipsoidalBump_Model(
        1,
        2,
        6,
        1.0,
        torch.float64,
        torch.device("cpu"),
        seg_width=1,
        inner_radius=0.15,
        outer_radius=3.0,
        quadrature_nodes=257,
    )
    _assert_canonical_init_is_safe_and_useful(model)
