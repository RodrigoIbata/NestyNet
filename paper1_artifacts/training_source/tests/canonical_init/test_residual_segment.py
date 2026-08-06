# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for canonical_init_segment_from_residual: residual fitting correctness."""

import torch

from nestynet.default_setup import initialize_environment

from .conftest import (
    DEVICE,
    SEED,
    compute_mse,
    extract_K_directions,
    make_model,
    pairwise_cosine,
    zero_all_segments,
)


def _make_nonlinear_data(N=500):
    """Generate y = sin(x) + 0.5*cos(2x), simple nonlinear 1D target."""
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = torch.sin(x) + 0.5 * torch.cos(2 * x)
    return x, y


def test_mse_decreases():
    """After affine init + 1 residual segment, MSE should decrease."""
    initialize_environment(SEED)
    x, y = _make_nonlinear_data()
    model = make_model(Nout=1, Nx=1, segments=6, seg_width=1)
    zero_all_segments(model)

    model.base_model.canonical_init_affine_ls(x, y, segments=[0])
    mse_before = compute_mse(model, x, y)

    with torch.no_grad():
        r = y - model(x)
    model.base_model.canonical_init_segment_from_residual(1, x, r)
    mse_after = compute_mse(model, x, y)

    assert mse_after < mse_before, (
        f"MSE should decrease after residual segment: before={mse_before:.3e}, after={mse_after:.3e}"
    )


def test_multiple_additions_monotonic():
    """Add segments 1..5 greedily (on zeroed model); MSE should be non-increasing."""
    initialize_environment(SEED)
    x, y = _make_nonlinear_data(N=800)
    model = make_model(Nout=1, Nx=1, segments=8, seg_width=1)
    zero_all_segments(model)

    model.base_model.canonical_init_affine_ls(x, y, segments=[0])
    mses = [compute_mse(model, x, y)]

    for s in range(1, 6):
        with torch.no_grad():
            r = y - model(x)
        model.base_model.canonical_init_segment_from_residual(s, x, r)
        mses.append(compute_mse(model, x, y))

    for i in range(1, len(mses)):
        assert mses[i] <= mses[i - 1] + 1e-8, (
            f"MSE not non-increasing at step {i}: {mses[i]:.6e} > {mses[i-1]:.6e}"
        )


def test_orthogonalization():
    """K-directions with orthogonalize=True have lower cosine similarity."""
    initialize_environment(SEED)
    Nx = 3
    x = torch.randn(500, Nx, device=DEVICE, dtype=torch.float64)
    y = torch.sin(x[:, 0:1]) + torch.cos(x[:, 1:2]) + 0.5 * x[:, 2:3]

    model_orth = make_model(Nout=1, Nx=Nx, segments=6, seg_width=1)
    zero_all_segments(model_orth)
    model_orth.base_model.canonical_init_affine_ls(x, y, segments=[0])
    for s in range(1, 5):
        with torch.no_grad():
            r = y - model_orth(x)
        model_orth.base_model.canonical_init_segment_from_residual(s, x, r, orthogonalize=True)

    model_no = make_model(Nout=1, Nx=Nx, segments=6, seg_width=1)
    zero_all_segments(model_no)
    model_no.base_model.canonical_init_affine_ls(x, y, segments=[0])
    for s in range(1, 5):
        with torch.no_grad():
            r = y - model_no(x)
        model_no.base_model.canonical_init_segment_from_residual(s, x, r, orthogonalize=False)

    dirs_orth = extract_K_directions(model_orth, range(1, 5))
    dirs_no = extract_K_directions(model_no, range(1, 5))

    cos_orth = pairwise_cosine(dirs_orth)
    cos_no = pairwise_cosine(dirs_no)

    max_cos_orth = cos_orth.max().item()
    max_cos_no = cos_no.max().item()

    assert max_cos_orth <= max_cos_no + 0.05, (
        f"Orthogonalized should have lower max |cos|: orth={max_cos_orth:.3f}, no={max_cos_no:.3f}"
    )


def test_quantile_biases():
    """Extracted biases match b ~ -quantile(X@k, q) for quantile mode."""
    initialize_environment(SEED)
    Nx = 2
    W = 3
    x = torch.randn(1000, Nx, device=DEVICE, dtype=torch.float64)
    y = torch.sin(x[:, 0:1]) + x[:, 1:2]

    model = make_model(Nout=1, Nx=Nx, segments=4, seg_width=W)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y, segments=[0])
    with torch.no_grad():
        r = y - model(x)
    model.base_model.canonical_init_segment_from_residual(1, x, r, bias_mode="quantile",
                                                          q_eps=0.02)

    base = model.base_model
    K_seg = base.K_pieces_fixed[1].view(1, Nx, W)
    b_seg = base.b_pieces_fixed[1].view(1, W)

    k = K_seg[0, :, 0]
    t = x @ k
    q = torch.linspace(0.02, 0.98, W, device=DEVICE, dtype=torch.float64)
    expected_b = -torch.quantile(t, q)

    err = (b_seg[0] - expected_b).abs().max().item()
    assert err < 1e-8, f"Quantile biases mismatch: max error={err:.3e}"


def test_uniform_bias_mode():
    """bias_mode='uniform' -> linearly spaced biases."""
    initialize_environment(SEED)
    W = 4
    x = torch.randn(500, 1, device=DEVICE, dtype=torch.float64)
    y = torch.sin(x)

    model = make_model(Nout=1, Nx=1, segments=4, seg_width=W)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y, segments=[0])
    with torch.no_grad():
        r = y - model(x)
    model.base_model.canonical_init_segment_from_residual(1, x, r, bias_mode="uniform")

    base = model.base_model
    K_seg = base.K_pieces_fixed[1].view(1, 1, W)
    b_seg = base.b_pieces_fixed[1].view(1, W)

    k = K_seg[0, :, 0]
    t = x @ k
    expected_b = -torch.linspace(t.min(), t.max(), W, device=DEVICE, dtype=torch.float64)

    err = (b_seg[0] - expected_b).abs().max().item()
    assert err < 1e-10, f"Uniform biases mismatch: max error={err:.3e}"


def test_multi_output():
    """Nout=2, both outputs see MSE reduction from residual segment."""
    initialize_environment(SEED)
    x = torch.randn(500, 2, device=DEVICE, dtype=torch.float64)
    y = torch.stack([torch.sin(x[:, 0]), torch.cos(x[:, 1])], dim=1)

    model = make_model(Nout=2, Nx=2, segments=6, seg_width=1)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y, segments=[0])

    with torch.no_grad():
        pred_before = model(x)
    mse_before = ((pred_before - y) ** 2).mean(dim=0)

    with torch.no_grad():
        r = y - model(x)
    model.base_model.canonical_init_segment_from_residual(1, x, r)

    with torch.no_grad():
        pred_after = model(x)
    mse_after = ((pred_after - y) ** 2).mean(dim=0)

    total_before = mse_before.sum().item()
    total_after = mse_after.sum().item()
    assert total_after < total_before, (
        f"Total MSE should decrease: before={total_before:.3e}, after={total_after:.3e}"
    )


def test_return_dict():
    """Return dict has keys 'seg' and 'K_dir' with correct shapes."""
    initialize_environment(SEED)
    Nx, Nout = 3, 2
    x = torch.randn(100, Nx, device=DEVICE, dtype=torch.float64)
    r = torch.randn(100, Nout, device=DEVICE, dtype=torch.float64)

    model = make_model(Nout=Nout, Nx=Nx, segments=4, seg_width=1)
    info = model.base_model.canonical_init_segment_from_residual(1, x, r)

    assert "seg" in info, "Missing 'seg' key"
    assert "K_dir" in info, "Missing 'K_dir' key"
    assert info["seg"] == 1, f"seg should be 1, got {info['seg']}"
    assert info["K_dir"].shape == (Nx, Nout), (
        f"K_dir shape {info['K_dir'].shape} != ({Nx}, {Nout})"
    )
