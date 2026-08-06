# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for reproducibility guarantees of canonical initialisation."""

import torch

from nestynet.default_setup import initialize_environment

from .conftest import DEVICE, SEED, make_model, zero_all_segments


def _make_data():
    x = torch.randn(500, 2, device=DEVICE, dtype=torch.float64)
    y = torch.sin(x[:, 0:1]) + 0.5 * x[:, 1:2] ** 2 + 1.0
    return x, y


def test_affine_same_data_same_params():
    """Two models with different random seeds, same data -> identical output after affine init."""
    x, y = _make_data()

    initialize_environment(111)
    model1 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model1)
    model1.base_model.canonical_init_affine_ls(x, y)

    initialize_environment(222)
    model2 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model2)
    model2.base_model.canonical_init_affine_ls(x, y)

    with torch.no_grad():
        out1 = model1(x)
        out2 = model2(x)
    max_diff = (out1 - out2).abs().max().item()
    assert max_diff < 1e-12, f"Affine init should be data-deterministic, max output diff={max_diff:.3e}"


def test_residual_segment_deterministic():
    """Same residual, zeroed prior segments -> identical segment parameters."""
    x, y = _make_data()
    r = torch.randn(500, 1, device=DEVICE, dtype=torch.float64)

    initialize_environment(111)
    model1 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model1)
    model1.base_model.canonical_init_segment_from_residual(1, x, r)

    initialize_environment(222)
    model2 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model2)
    model2.base_model.canonical_init_segment_from_residual(1, x, r)

    base1 = model1.base_model
    base2 = model2.base_model
    for piece_name in ['a_pieces_fixed', 'b_pieces_fixed', 'K_pieces_fixed']:
        p1 = getattr(base1, piece_name)[1]
        p2 = getattr(base2, piece_name)[1]
        diff = (p1 - p2).abs().max().item()
        assert diff < 1e-14, f"Residual segment not deterministic for {piece_name}, diff={diff:.3e}"


def test_greedy_fully_deterministic():
    """Full greedy on same data -> all initialised params identical."""
    x, y = _make_data()

    initialize_environment(111)
    model1 = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    model1.base_model.canonical_init_greedy(x, y, segments=list(range(6)))

    initialize_environment(222)
    model2 = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    model2.base_model.canonical_init_greedy(x, y, segments=list(range(6)))

    with torch.no_grad():
        out1 = model1(x)
        out2 = model2(x)
    max_diff = (out1 - out2).abs().max().item()
    assert max_diff < 1e-12, f"Greedy init not deterministic, max output diff={max_diff:.3e}"


def test_different_data_different_params():
    """Different data -> different parameters (confirming it's data-driven)."""
    x1 = torch.randn(500, 2, device=DEVICE, dtype=torch.float64)
    y1 = torch.sin(x1[:, 0:1])

    x2 = torch.randn(500, 2, device=DEVICE, dtype=torch.float64) * 5
    y2 = torch.cos(x2[:, 0:1])

    initialize_environment(SEED)
    model1 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model1)
    model1.base_model.canonical_init_affine_ls(x1, y1)

    initialize_environment(SEED)
    model2 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model2)
    model2.base_model.canonical_init_affine_ls(x2, y2)

    with torch.no_grad():
        out1 = model1(x1)
        out2 = model2(x1)
    diff = (out1 - out2).abs().max().item()
    assert diff > 1e-4, f"Different data should yield different params, but max diff={diff:.3e}"


def test_double_call_idempotent():
    """Call canonical_init_affine_ls twice -> same result."""
    x, y = _make_data()

    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y)
    with torch.no_grad():
        out1 = model(x).clone()

    model.base_model.canonical_init_affine_ls(x, y)
    with torch.no_grad():
        out2 = model(x)

    max_diff = (out1 - out2).abs().max().item()
    assert max_diff < 1e-14, f"Double call not idempotent, max diff={max_diff:.3e}"


def test_data_order_independence():
    """Shuffled data -> same parameters (LS is order-invariant)."""
    x, y = _make_data()

    initialize_environment(SEED)
    model1 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model1)
    model1.base_model.canonical_init_affine_ls(x, y)

    perm = torch.randperm(x.shape[0], device=DEVICE)
    x_shuf = x[perm]
    y_shuf = y[perm]

    initialize_environment(SEED)
    model2 = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model2)
    model2.base_model.canonical_init_affine_ls(x_shuf, y_shuf)

    with torch.no_grad():
        out1 = model1(x)
        out2 = model2(x)
    max_diff = (out1 - out2).abs().max().item()
    assert max_diff < 1e-10, f"Data order should not matter, max diff={max_diff:.3e}"
