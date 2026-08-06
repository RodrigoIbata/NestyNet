# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for low-overlap property of canonical initialisation vs random."""

import math

import torch

from nestynet.default_setup import initialize_environment

from .conftest import DEVICE, SEED, extract_K_directions, make_model, pairwise_cosine


def _canonical_model(Nx, segments):
    """Create a model with canonical greedy init."""
    x = torch.randn(500, Nx, device=DEVICE, dtype=torch.float64)
    y = torch.sin(x[:, 0:1]) + 0.3 * x.sum(dim=1, keepdim=True)
    model = make_model(Nout=1, Nx=Nx, segments=segments, seg_width=1)
    model.base_model.canonical_init_greedy(x, y, segments=list(range(segments)),
                                           orthogonalize=True)
    return model


def _random_model(Nx, segments):
    """Create a model with default random init (no canonical)."""
    model = make_model(Nout=1, Nx=Nx, segments=segments, seg_width=1)
    return model


def test_canonical_vs_random_overlap():
    """Canonical init has fewer co-linear K-directions than random."""
    initialize_environment(SEED)
    Nx, S = 4, 8

    model_can = _canonical_model(Nx, S)
    dirs_can = extract_K_directions(model_can, range(1, S))
    cos_can = pairwise_cosine(dirs_can)

    initialize_environment(SEED + 1)
    model_rnd = _random_model(Nx, S)
    dirs_rnd = extract_K_directions(model_rnd, range(S))
    cos_rnd = pairwise_cosine(dirs_rnd)

    max_can = cos_can.max().item()
    max_rnd = cos_rnd.max().item()

    assert max_can <= max_rnd + 0.15, (
        f"Canonical max |cos|={max_can:.3f} should be <= random max |cos|={max_rnd:.3f} + tolerance"
    )


def test_orthogonalized_vs_not():
    """orthogonalize=True gives lower max |cos(theta)|."""
    initialize_environment(SEED)
    Nx, S = 5, 8
    x = torch.randn(500, Nx, device=DEVICE, dtype=torch.float64)
    y = torch.sin(x[:, 0:1]) + x[:, 1:2] ** 2 + 0.5 * x[:, 2:3]

    model_orth = make_model(Nout=1, Nx=Nx, segments=S, seg_width=1)
    model_orth.base_model.canonical_init_greedy(x, y, segments=list(range(S)),
                                                 orthogonalize=True)
    dirs_orth = extract_K_directions(model_orth, range(1, S))
    cos_orth = pairwise_cosine(dirs_orth)

    initialize_environment(SEED)
    model_no = make_model(Nout=1, Nx=Nx, segments=S, seg_width=1)
    model_no.base_model.canonical_init_greedy(x, y, segments=list(range(S)),
                                               orthogonalize=False)
    dirs_no = extract_K_directions(model_no, range(1, S))
    cos_no = pairwise_cosine(dirs_no)

    max_orth = cos_orth.max().item()
    max_no = cos_no.max().item()

    assert max_orth <= max_no + 0.05, (
        f"Orthogonalized max |cos|={max_orth:.3f} should be <= non-orth max |cos|={max_no:.3f}"
    )


def test_K_direction_angular_spread():
    """Min pairwise angle > threshold (e.g. 5 deg) for canonical init."""
    initialize_environment(SEED)
    Nx, S = 6, 6
    model = _canonical_model(Nx, S)
    dirs = extract_K_directions(model, range(1, S))

    cos_mat = pairwise_cosine(dirs)
    n = len(dirs)
    if n < 2:
        return

    max_cos = cos_mat.max().item()
    if max_cos > 1.0 - 1e-10:
        min_angle_deg = 0.0
    else:
        min_angle_deg = math.degrees(math.acos(min(max_cos, 1.0)))

    assert min_angle_deg > 5.0, (
        f"Min pairwise angle = {min_angle_deg:.1f} deg is too small (should be > 5 deg)"
    )


def test_condition_number():
    """K-direction matrix condition number: canonical < random (or at least reasonable)."""
    initialize_environment(SEED)
    Nx, S = 4, 6

    model_can = _canonical_model(Nx, S)
    dirs_can = extract_K_directions(model_can, range(1, S))
    if len(dirs_can) < 2:
        return
    D_can = torch.stack([d.squeeze(0) for d in dirs_can], dim=0)
    cond_can = torch.linalg.cond(D_can.float()).item()

    initialize_environment(SEED + 1)
    model_rnd = _random_model(Nx, S)
    dirs_rnd = extract_K_directions(model_rnd, range(S))
    D_rnd = torch.stack([d.squeeze(0) for d in dirs_rnd[:S - 1]], dim=0)
    cond_rnd = torch.linalg.cond(D_rnd.float()).item()

    assert cond_can < 1e6, (
        f"Canonical condition number {cond_can:.1f} is too large"
    )
    assert cond_can <= cond_rnd * 5, (
        f"Canonical cond={cond_can:.1f} should be <= 5x random cond={cond_rnd:.1f}"
    )
