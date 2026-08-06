# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for robustness under pathological inputs."""

import torch

from nestynet.default_setup import initialize_environment

from .conftest import SEED, compute_mse, make_affine_data, make_model, zero_all_segments


def test_single_segment():
    """num_segments=1, affine init works."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=1, seg_width=1)
    x, y = make_affine_data(Nx=2, Nout=1, N=200, beta=[[1.0], [0.5]], intercept=[0.3])
    info = model.base_model.canonical_init_affine_ls(x, y, segments=[0])
    assert "beta" in info


def test_very_few_data_points(device, dtype):
    """N=5, ridge regularisation prevents crash."""
    initialize_environment(SEED)
    x = torch.randn(5, 3, device=device, dtype=dtype)
    y = torch.randn(5, 1, device=device, dtype=dtype)
    model = make_model(Nout=1, Nx=3, segments=4, seg_width=1)
    info = model.base_model.canonical_init_affine_ls(x, y, ridge=1e-4)
    assert "beta" in info
    with torch.no_grad():
        out = model(x)
    assert torch.isfinite(out).all(), "Output contains NaN/Inf with few data points"


def test_high_dim_input(device, dtype):
    """Nx=20, affine init works."""
    initialize_environment(SEED)
    Nx = 20
    beta = torch.randn(Nx, 1, device=device, dtype=dtype)
    x, y = make_affine_data(Nx=Nx, Nout=1, N=200, beta=beta, intercept=[1.0])
    model = make_model(Nout=1, Nx=Nx, segments=4, seg_width=1)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y)
    mse = compute_mse(model, x, y)
    assert mse < 1e-4, f"High-dim (Nx=20) MSE too large: {mse:.3e}"


def test_y_sigma_scalar():
    """y_sigma as a scalar, no crash."""
    initialize_environment(SEED)
    x, y = make_affine_data(Nx=2, Nout=1, N=200, beta=[[1.0], [0.5]], intercept=[0.3])
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    info = model.base_model.canonical_init_affine_ls(x, y, y_sigma=0.1)
    assert "beta" in info
    with torch.no_grad():
        out = model(x)
    assert torch.isfinite(out).all()


def test_y_sigma_per_sample(device, dtype):
    """y_sigma per-sample (B,), correct shapes handled."""
    initialize_environment(SEED)
    N = 200
    x, y = make_affine_data(Nx=2, Nout=1, N=N, beta=[[1.0], [0.5]], intercept=[0.3])
    sigma = torch.rand(N, device=device, dtype=dtype) + 0.1
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    info = model.base_model.canonical_init_affine_ls(x, y, y_sigma=sigma)
    assert "beta" in info


def test_y_sigma_per_sample_per_output(device, dtype):
    """y_sigma per-sample-per-output (B, Nout), full heteroscedastic."""
    initialize_environment(SEED)
    N, Nout = 200, 2
    x, y = make_affine_data(Nx=2, Nout=Nout, N=N,
                            beta=[[1.0, 0.5], [0.3, -0.2]], intercept=[0.3, 1.0])
    sigma = torch.rand(N, Nout, device=device, dtype=dtype) + 0.1
    model = make_model(Nout=Nout, Nx=2, segments=4, seg_width=1)
    info = model.base_model.canonical_init_affine_ls(x, y, y_sigma=sigma)
    assert "beta" in info


def test_ridge_sensitivity():
    """Vary ridge 1e-12..1.0, observe shrinkage in beta magnitude."""
    initialize_environment(SEED)
    x, y = make_affine_data(Nx=3, Nout=1, N=200, beta=[[3.0], [-2.0], [1.5]], intercept=[0.5])

    betas = []
    ridges = [1e-12, 1e-6, 1e-2, 1.0]
    for ridge in ridges:
        model = make_model(Nout=1, Nx=3, segments=4, seg_width=1)
        info = model.base_model.canonical_init_affine_ls(x, y, ridge=ridge)
        betas.append(info["beta"].norm().item())

    assert betas[-1] < betas[0], (
        f"Higher ridge should shrink beta: ridge=1e-12 norm={betas[0]:.3f}, ridge=1.0 norm={betas[-1]:.3f}"
    )


def test_zero_target(device, dtype):
    """y=0 everywhere -> beta~0, intercept~0, output~0."""
    initialize_environment(SEED)
    x = torch.randn(200, 2, device=device, dtype=dtype)
    y = torch.zeros(200, 1, device=device, dtype=dtype)
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model)
    info = model.base_model.canonical_init_affine_ls(x, y)

    assert info["beta"].abs().max().item() < 1e-6, "beta should be ~0 for zero target"
    assert info["intercept"].abs().max().item() < 1e-6, "intercept should be ~0"
    mse = compute_mse(model, x, y)
    assert mse < 1e-10, f"MSE should be ~0 for zero target: {mse:.3e}"


def test_seg_width_1():
    """seg_width=1, single hinge per segment works."""
    initialize_environment(SEED)
    x, y = make_affine_data(Nx=2, Nout=1, N=200, beta=[[1.5], [-0.8]], intercept=[0.5])
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y)
    mse = compute_mse(model, x, y)
    assert mse < 1e-8, f"seg_width=1 MSE too large: {mse:.3e}"


def test_update_seed_flag():
    """update_seed=True -> seed updated; update_seed=False -> seed preserved."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    base = model.base_model
    x, y = make_affine_data(Nx=2, Nout=1, N=200, beta=[[1.0], [0.5]], intercept=[0.3])

    orig_seed_a0 = base._seed_a[0].clone()

    base.canonical_init_affine_ls(x, y, update_seed=False)
    assert torch.equal(base._seed_a[0], orig_seed_a0), "Seed should be preserved with update_seed=False"

    base.canonical_init_affine_ls(x, y, update_seed=True)
    assert not torch.equal(base._seed_a[0], orig_seed_a0), (
        "Seed should be updated with update_seed=True"
    )
    assert torch.equal(base._seed_a[0], base.a_pieces_fixed[0]), (
        "Seed should match current fixed params after update_seed=True"
    )
