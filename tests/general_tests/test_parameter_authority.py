# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Contracts for the segmented model's explicit parameter-authority directions."""

import torch

from nestynet.nets import NestyNet_Model


def _model():
    return NestyNet_Model(
        "G_Model",
        1,
        1,
        3,
        0.1,
        torch.float64,
        torch.device("cpu"),
        seg_width=1,
    ).base_model


def _fixed_flat(base, group):
    return torch.cat(
        [piece.reshape(-1) for piece in getattr(base, f"{group}_pieces_fixed")]
    )


def _effective_flat(base, group):
    position = {"a": 0, "b": 1, "c": 2, "K": 3}[group]
    return torch.cat([piece.reshape(-1) for piece in base.get_parameters()[position]])


def test_full_tsop_load_updates_fixed_and_fit_representations_atomically():
    base = _model()
    groups = base._parameter_group_names
    total = sum(_fixed_flat(base, group).numel() for group in groups)
    values = torch.linspace(-2.0, 3.0, total, dtype=torch.float64)

    base.load_full_parameters_tsop_(values)

    cursor = 0
    for group in groups:
        count = _fixed_flat(base, group).numel()
        expected = values[cursor : cursor + count]
        cursor += count
        torch.testing.assert_close(_fixed_flat(base, group), expected)
        torch.testing.assert_close(_effective_flat(base, group), expected)


def test_reindexing_preserves_the_complete_effective_parameter_state():
    base = _model()
    with torch.no_grad():
        for offset, group in enumerate(base._parameter_group_names, start=1):
            fit = getattr(base, f"{group}_fit")
            if fit is not None and fit.numel():
                fit.add_(float(offset))

    before = {
        group: _effective_flat(base, group).detach().clone()
        for group in base._parameter_group_names
    }
    indices = {
        group: torch.arange(0, before[group].numel(), 2, dtype=torch.long)
        for group in base._parameter_group_names
    }

    base.commit_fit_parameters_to_fixed_()
    base.set_fitting_parameters(
        indices["a"], indices["b"], indices["c"], indices["K"]
    )

    for group in base._parameter_group_names:
        torch.testing.assert_close(_effective_flat(base, group), before[group])


def test_materializing_one_missing_group_does_not_rebuild_live_groups():
    base = _model()
    a_index = torch.tensor([0], dtype=torch.long)
    base.set_fitting_parameters(a_index, None, None, None)
    a_fit = base.a_fit
    with torch.no_grad():
        a_fit.fill_(123.0)

    base.commit_fixed_parameters_to_fit_(groups=("b",))

    assert base.a_fit is a_fit
    torch.testing.assert_close(base.a_fit, torch.tensor([123.0], dtype=torch.float64))
    assert base.b_fit is not None
    assert base.K_fit is None


def test_partial_fit_full_load_keeps_fixed_only_and_fitted_coordinates_coherent():
    base = _model()
    full = {group: _fixed_flat(base, group) for group in base._parameter_group_names}
    indices = {
        group: torch.arange(0, full[group].numel(), 2, dtype=torch.long)
        for group in base._parameter_group_names
    }
    base.set_fitting_parameters(
        indices["a"], indices["b"], indices["c"], indices["K"]
    )
    total = sum(tensor.numel() for tensor in full.values())
    values = torch.linspace(5.0, 9.0, total, dtype=torch.float64)

    base.load_full_parameters_tsop_(values)

    cursor = 0
    for group in base._parameter_group_names:
        count = full[group].numel()
        expected = values[cursor : cursor + count]
        cursor += count
        torch.testing.assert_close(_fixed_flat(base, group), expected)
        torch.testing.assert_close(_effective_flat(base, group), expected)
