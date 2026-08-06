# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for canonical_init_affine_ls: exact affine embedding via the softplus identity."""

import torch

from nestynet.default_setup import initialize_environment

from .conftest import SEED, compute_mse, make_affine_data, make_model, zero_all_segments


def test_1d_affine_exact():
    """y = 2.5x + 1.3, should reproduce exactly via softplus identity."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    zero_all_segments(model)
    x, y = make_affine_data(Nx=1, Nout=1, N=500, beta=[[2.5]], intercept=[1.3])
    model.base_model.canonical_init_affine_ls(x, y, segments=[0, 1, 2])
    mse = compute_mse(model, x, y)
    assert mse < 1e-10, f"1D affine MSE too large: {mse:.3e}"


def test_multi_dim_single_output():
    """y = 1.5*x0 - 0.8*x1 + 2.1*x2 + 0.4, Nx=3, Nout=1."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=3, segments=4, seg_width=1)
    zero_all_segments(model)
    x, y = make_affine_data(Nx=3, Nout=1, N=500, beta=[[1.5], [-0.8], [2.1]], intercept=[0.4])
    model.base_model.canonical_init_affine_ls(x, y)
    mse = compute_mse(model, x, y)
    assert mse < 1e-8, f"Multi-D single output MSE too large: {mse:.3e}"


def test_multi_dim_multi_output():
    """y = Ax + c, Nout=2, Nx=2."""
    initialize_environment(SEED)
    model = make_model(Nout=2, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model)
    beta = [[1.0, -0.5], [0.3, 2.0]]
    x, y = make_affine_data(Nx=2, Nout=2, N=500, beta=beta, intercept=[0.7, -1.2])
    model.base_model.canonical_init_affine_ls(x, y)
    mse = compute_mse(model, x, y)
    assert mse < 1e-8, f"Multi-D multi-output MSE too large: {mse:.3e}"


def test_without_intercept():
    """include_intercept=False on y=2.5x (no intercept in data)."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    zero_all_segments(model)
    x, y = make_affine_data(Nx=1, Nout=1, N=500, beta=[[2.5]], intercept=[0.0])
    model.base_model.canonical_init_affine_ls(x, y, include_intercept=False)
    mse = compute_mse(model, x, y)
    assert mse < 1e-10, f"No-intercept MSE too large: {mse:.3e}"


def test_intercept_flag_matters():
    """include_intercept=False on data with nonzero intercept -> worse MSE."""
    initialize_environment(SEED)
    x, y = make_affine_data(Nx=1, Nout=1, N=500, beta=[[2.5]], intercept=[5.0])

    model_with = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    zero_all_segments(model_with)
    model_with.base_model.canonical_init_affine_ls(x, y, include_intercept=True)
    mse_with = compute_mse(model_with, x, y)

    model_without = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    zero_all_segments(model_without)
    model_without.base_model.canonical_init_affine_ls(x, y, include_intercept=False)
    mse_without = compute_mse(model_without, x, y)

    assert mse_without > mse_with, (
        f"Intercept flag should matter: with={mse_with:.3e}, without={mse_without:.3e}"
    )


def test_weighted_regression(device, dtype):
    """Heteroscedastic y_sigma -> different beta than unweighted."""
    initialize_environment(SEED)
    x, y = make_affine_data(Nx=2, Nout=1, N=500, beta=[[1.0], [2.0]], intercept=[0.5],
                            noise_std=0.5)
    sigma = torch.ones(500, 1, device=device, dtype=dtype)
    sigma[:250] = 0.1

    model_uw = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    info_uw = model_uw.base_model.canonical_init_affine_ls(x, y)

    model_w = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    info_w = model_w.base_model.canonical_init_affine_ls(x, y, y_sigma=sigma)

    diff = (info_uw["beta"] - info_w["beta"]).abs().max().item()
    assert diff > 1e-4, f"Weighted vs unweighted beta should differ, max diff={diff:.3e}"


def test_high_dimensional(device, dtype):
    """Affine in 10D."""
    initialize_environment(SEED)
    Nx = 10
    beta = torch.randn(Nx, 1, device=device, dtype=dtype)
    intercept = torch.tensor([3.0], device=device, dtype=dtype)
    x, y = make_affine_data(Nx=Nx, Nout=1, N=1000, beta=beta, intercept=intercept)
    model = make_model(Nout=1, Nx=Nx, segments=4, seg_width=1)
    zero_all_segments(model)
    model.base_model.canonical_init_affine_ls(x, y)
    mse = compute_mse(model, x, y)
    assert mse < 1e-7, f"High-dim MSE too large: {mse:.3e}"


def test_softplus_identity_direct(device, dtype):
    """|softplus(z) - softplus(-z) - z| < eps for z in [-20, 20]."""
    z = torch.linspace(-20, 20, 10000, device=device, dtype=dtype)
    sp = torch.nn.functional.softplus
    residual = sp(z) - sp(-z) - z
    max_err = residual.abs().max().item()
    assert max_err < 1e-8, f"Softplus identity violated, max error: {max_err:.3e}"


def test_return_dict_structure():
    """Keys beta, intercept, used_slots present with correct shapes."""
    initialize_environment(SEED)
    Nx, Nout = 3, 2
    model = make_model(Nout=Nout, Nx=Nx, segments=4, seg_width=1)
    x, y = make_affine_data(Nx=Nx, Nout=Nout, N=100, beta=torch.ones(Nx, Nout),
                            intercept=torch.zeros(Nout))
    info = model.base_model.canonical_init_affine_ls(x, y)

    assert "beta" in info, "Missing 'beta' key"
    assert "intercept" in info, "Missing 'intercept' key"
    assert "used_slots" in info, "Missing 'used_slots' key"

    assert info["beta"].shape == (Nx, Nout), f"beta shape {info['beta'].shape} != ({Nx}, {Nout})"
    assert info["intercept"].shape == (Nout,), (
        f"intercept shape {info['intercept'].shape} != ({Nout},)"
    )
    assert isinstance(info["used_slots"], dict), "used_slots should be dict"
    assert "pos" in info["used_slots"], "used_slots missing 'pos'"
    assert "neg" in info["used_slots"], "used_slots missing 'neg'"
    assert "const" in info["used_slots"], "used_slots missing 'const'"


def test_constant_target(device, dtype):
    """y = 5 (constant), beta ~ 0, intercept ~ 5."""
    initialize_environment(SEED)
    x = torch.randn(500, 2, device=device, dtype=dtype)
    y = torch.full((500, 1), 5.0, device=device, dtype=dtype)
    model = make_model(Nout=1, Nx=2, segments=4, seg_width=1)
    zero_all_segments(model)
    info = model.base_model.canonical_init_affine_ls(x, y)

    beta_max = info["beta"].abs().max().item()
    intercept_err = (info["intercept"] - 5.0).abs().item()
    assert beta_max < 1e-6, f"beta should be ~0 for constant target, max |beta|={beta_max:.3e}"
    assert intercept_err < 1e-6, f"intercept should be ~5, error={intercept_err:.3e}"

    mse = compute_mse(model, x, y)
    assert mse < 1e-8, f"Constant target MSE too large: {mse:.3e}"
