# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Integration tests: SegmentedAdaptor training with canonical progressive init."""

import torch

from nestynet.adaptors import SegmentedAdaptor
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

from .conftest import DEVICE, SEED, compute_mse, make_model


def _train_model(model, x, y, active_segments, max_epochs=50):
    """Train with LM optimizer, return final MSE."""
    adapt = SegmentedAdaptor(model, segments=active_segments)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=min(len(x), 2000), shuffle=False, drop_last=True
    )
    cfg = LMConfig(LM_strategy='direct_solve', max_iter=max_epochs, iter_info=0, chisq_tol=1e-12)

    def factory(_):
        return ResidualsModule([adapt], dataloader=loader, device=DEVICE)

    opt = Predictive_LM_Optimizer(list(adapt.parameters()), [factory], cfg=cfg)
    for _ in range(max_epochs):
        opt.step()
        if opt.state.get('halt'):
            break

    return compute_mse(model, x, y)


def _progressive_train(model, x, y, num_segments, epochs_per_stage=50):
    """Progressive canonical init + training, returns list of MSEs per stage."""
    base = model.base_model
    base.enable_segment_introduction(True, reset_state=True, zero_all=True)
    mses = []

    for n in range(1, num_segments + 1):
        active = torch.arange(n, device=DEVICE)
        base.set_active_segments(active)

        if n == 1:
            base.canonical_init_affine_ls(x, y, segments=[0], update_seed=True)
        else:
            with torch.no_grad():
                r = y - model(x)
            base.canonical_init_segment_from_residual(n - 1, x, r, update_seed=True)

        mse = _train_model(model, x, y, active, max_epochs=epochs_per_stage)
        mses.append(mse)

    return mses


def test_sin_1d():
    """sin(x): canonical progressive produces a reasonable fit."""
    initialize_environment(SEED)
    N, S = 500, 6
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = torch.sin(x)

    model_can = make_model(Nout=1, Nx=1, segments=S, seg_width=1)
    mses_can = _progressive_train(model_can, x, y, S, epochs_per_stage=50)

    assert mses_can[-1] < 0.1, f"sin(x) canonical final MSE too large: {mses_can[-1]:.3e}"
    assert mses_can[-1] < mses_can[0], (
        f"No improvement: first={mses_can[0]:.3e}, last={mses_can[-1]:.3e}"
    )


def test_polynomial():
    """x^3 - 2x^2 + 0.5x + 1: affine captures dominant terms."""
    initialize_environment(SEED)
    N, S = 500, 6
    x = torch.linspace(-2, 2, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = x ** 3 - 2 * x ** 2 + 0.5 * x + 1

    model = make_model(Nout=1, Nx=1, segments=S, seg_width=1)
    mses = _progressive_train(model, x, y, S, epochs_per_stage=50)

    assert mses[-1] < 1.0, f"Polynomial final MSE too large: {mses[-1]:.3e}"


def test_multi_frequency():
    """sin(x) + 0.5*cos(2x) + 0.1*sin(10x): progressive fit improves materially."""
    initialize_environment(SEED)
    N, S = 800, 8
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = torch.sin(x) + 0.5 * torch.cos(2 * x) + 0.1 * torch.sin(10 * x)

    model = make_model(Nout=1, Nx=1, segments=S, seg_width=1)
    mses = _progressive_train(model, x, y, S, epochs_per_stage=80)

    assert mses[-1] < 0.90 * mses[0], (
        f"Multi-frequency: insufficient end-to-end improvement. MSEs: {mses}"
    )


def test_fewer_segments_efficiency():
    """Canonical with K segments achieves a reasonable MSE."""
    initialize_environment(SEED)
    N = 500
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = torch.sin(x) + 0.3 * torch.cos(3 * x)

    model_can = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    mses_can = _progressive_train(model_can, x, y, 4, epochs_per_stage=80)

    assert mses_can[-1] < 0.1, (
        f"Canonical 4-seg MSE too large: {mses_can[-1]:.3e}"
    )
    assert mses_can[-1] < mses_can[0], (
        f"No improvement from adding segments: first={mses_can[0]:.3e}, last={mses_can[-1]:.3e}"
    )


def test_2d_input():
    """sin(x0) * cos(x1): final MSE < threshold."""
    initialize_environment(SEED)
    N, S = 500, 8
    x = torch.randn(N, 2, device=DEVICE, dtype=torch.float64)
    y = (torch.sin(x[:, 0]) * torch.cos(x[:, 1])).unsqueeze(1)

    model = make_model(Nout=1, Nx=2, segments=S, seg_width=1)
    mses = _progressive_train(model, x, y, S, epochs_per_stage=80)

    assert mses[-1] < 0.5, f"2D input final MSE too large: {mses[-1]:.3e}"


def test_multi_output():
    """[sin(x), cos(x)]: both outputs improve."""
    initialize_environment(SEED)
    N, S = 500, 6
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = torch.cat([torch.sin(x), torch.cos(x)], dim=1)

    model = make_model(Nout=2, Nx=1, segments=S, seg_width=1)
    base = model.base_model
    base.enable_segment_introduction(True, reset_state=True, zero_all=True)

    for n in range(1, S + 1):
        active = torch.arange(n, device=DEVICE)
        base.set_active_segments(active)
        if n == 1:
            base.canonical_init_affine_ls(x, y, segments=[0], update_seed=True)
        else:
            with torch.no_grad():
                r = y - model(x)
            base.canonical_init_segment_from_residual(n - 1, x, r, update_seed=True)

    adapt = SegmentedAdaptor(model, segments=torch.arange(S, device=DEVICE))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=500, shuffle=False, drop_last=True
    )
    cfg = LMConfig(LM_strategy='direct_solve', max_iter=100, iter_info=0, chisq_tol=1e-12)

    def factory(_):
        return ResidualsModule([adapt], dataloader=loader, device=DEVICE)

    opt = Predictive_LM_Optimizer(list(adapt.parameters()), [factory], cfg=cfg)
    for _ in range(100):
        opt.step()
        if opt.state.get('halt'):
            break

    with torch.no_grad():
        pred = model(x)
    mse_per_output = ((pred - y) ** 2).mean(dim=0)

    for o in range(2):
        assert mse_per_output[o].item() < 0.1, (
            f"Output {o} MSE too large: {mse_per_output[o].item():.3e}"
        )
