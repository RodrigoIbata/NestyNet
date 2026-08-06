# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for segment lifecycle management: enable_segment_introduction / set_active_segments."""

import torch

from nestynet.default_setup import initialize_environment

from .conftest import DEVICE, SEED, compute_mse, make_model


def test_initial_state_zeroed():
    """After enable_segment_introduction(True, zero_all=True), model output ~ 0."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    model.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)

    x = torch.randn(100, 2, device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        out = model(x)
    max_out = out.abs().max().item()
    assert max_out < 1e-10, f"Output should be ~0 after zero_all, max |out|={max_out:.3e}"


def test_first_activation_restores_seed():
    """set_active_segments([0]) -> segment 0 has nonzero (seed) values in pieces_fixed."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    base = model.base_model

    seed_a0 = base._seed_a[0].clone()

    base.enable_segment_introduction(True, reset_state=True, zero_all=True)
    base.set_active_segments(torch.tensor([0], device=DEVICE))

    restored_a0 = base.a_pieces_fixed[0]
    assert torch.allclose(restored_a0, seed_a0), "Segment 0 should have seed values restored"

    base._refresh_parameters_from_fixed()
    x = torch.randn(100, 2, device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        out = model(x)
    assert out.abs().max().item() > 1e-6, "Output should be nonzero after activating segment 0"


def test_progressive_activation():
    """[0] -> [0,1] -> [0,1,2]: only new segments get restored."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    base = model.base_model

    seed_a = [base._seed_a[s].clone() for s in range(6)]

    base.enable_segment_introduction(True, reset_state=True, zero_all=True)

    base.set_active_segments(torch.tensor([0], device=DEVICE))
    assert torch.allclose(base.a_pieces_fixed[0], seed_a[0])

    base.a_pieces_fixed[0].fill_(99.0)

    base.set_active_segments(torch.tensor([0, 1], device=DEVICE))
    assert base.a_pieces_fixed[0].abs().max().item() == 99.0, (
        "Segment 0 should keep its modified value"
    )
    assert torch.allclose(base.a_pieces_fixed[1], seed_a[1]), (
        "Segment 1 should be restored to seed"
    )

    base.set_active_segments(torch.tensor([0, 1, 2], device=DEVICE))
    assert base.a_pieces_fixed[0].abs().max().item() == 99.0, (
        "Segment 0 still keeps modified value"
    )
    assert torch.allclose(base.a_pieces_fixed[2], seed_a[2]), (
        "Segment 2 should be restored to seed"
    )


def test_re_activation_preserves_params():
    """Modify seg 0, then activate [0,1] -> seg 0 unchanged."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    base = model.base_model
    base.enable_segment_introduction(True, reset_state=True, zero_all=True)

    base.set_active_segments(torch.tensor([0], device=DEVICE))
    base.a_pieces_fixed[0].fill_(42.0)

    base.set_active_segments(torch.tensor([0, 1], device=DEVICE))
    assert (base.a_pieces_fixed[0] == 42.0).all(), (
        "Segment 0 params should be preserved after re-activation"
    )


def test_never_introduced_hard_zero():
    """Activate [0,2,4], segments 1,3,5 should be exactly zero."""
    initialize_environment(SEED)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    base = model.base_model
    base.enable_segment_introduction(True, reset_state=True, zero_all=True)

    base.set_active_segments(torch.tensor([0, 2, 4], device=DEVICE))

    for s in [1, 3, 5]:
        a_val = base.a_pieces_fixed[s].abs().max().item()
        b_val = base.b_pieces_fixed[s].abs().max().item()
        K_val = base.K_pieces_fixed[s].abs().max().item()
        assert a_val == 0.0, f"Segment {s} a should be zero, got {a_val}"
        assert b_val == 0.0, f"Segment {s} b should be zero, got {b_val}"
        assert K_val == 0.0, f"Segment {s} K should be zero, got {K_val}"


def test_full_canonical_workflow():
    """Canonical init + segment intro mode -> MSE decreases as segments added."""
    initialize_environment(SEED)
    x = torch.linspace(-3, 3, 500, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    y = torch.sin(x) + 0.5 * torch.cos(2 * x)

    model = make_model(Nout=1, Nx=1, segments=6, seg_width=1)
    base = model.base_model

    base.enable_segment_introduction(True, reset_state=True, zero_all=True)

    mses = []

    for n_seg in range(1, 6):
        active = torch.arange(n_seg, device=DEVICE)
        base.set_active_segments(active)

        if n_seg == 1:
            base.canonical_init_affine_ls(x, y, segments=[0], update_seed=True)
        else:
            with torch.no_grad():
                r = y - model(x)
            base.canonical_init_segment_from_residual(n_seg - 1, x, r, update_seed=True)

        mses.append(compute_mse(model, x, y))

    for i in range(1, len(mses)):
        assert mses[i] <= mses[i - 1] + 1e-6, (
            f"MSE not decreasing: step {i}: {mses[i]:.6e} > {mses[i-1]:.6e}"
        )
