# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""The hard-to-vary certificate.

The decisive, unit-correct discriminant is the observable degrees of freedom
of the function-space posterior set against the number of parameters: an
easy-to-vary explanation has many parameter combinations producing the same
observable function.  Over-parameterize a fit and its observable content
stays put while the free-to-vary subspace grows -- that is the contrast these
tests exercise, on two fits of the *same* data.

The verdict thresholds are heuristics; the measurements are not.  Tests here
pin the measurements and the reporting contract, not the threshold values.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.stat import HardToVaryReport, SisterModel, hard_to_vary_report

ANCHOR = np.linspace(-1.8, 1.8, 24).reshape(-1, 1)
EXTENDED = np.linspace(-6.0, 6.0, 24).reshape(-1, 1)


def _sister_with_segments(fit_runner, n_segments):
    initialize_environment(11)
    device = torch.device("cpu")
    X = torch.linspace(-2.0, 2.0, 48, dtype=dtype).unsqueeze(1)
    sigma = torch.full_like(X, 0.05)
    Y = torch.tanh(1.5 * X) + sigma * torch.randn(
        X.shape, generator=torch.Generator().manual_seed(1), dtype=dtype
    )
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, n_segments, 0.1, dtype, device
    ).to(device).to(dtype)
    fit_runner(model, X, Y, sigma, n_segments, max_iter=300, device=device)
    return SisterModel.from_fit(model, X, Y, sigma, flavor="posterior", rcond=1e-10)


@pytest.fixture(scope="module")
def lean_sister(fit_runner):
    return _sister_with_segments(fit_runner, 3)


@pytest.fixture(scope="module")
def bloated_sister(fit_runner):
    return _sister_with_segments(fit_runner, 16)


@pytest.fixture(scope="module")
def lean_report(lean_sister):
    return hard_to_vary_report(lean_sister, ANCHOR, extended_points=EXTENDED)


@pytest.fixture(scope="module")
def bloated_report(bloated_sister):
    return hard_to_vary_report(bloated_sister, ANCHOR, extended_points=EXTENDED)


# ----------------------------------------------------------------------


def test_report_is_internally_consistent(lean_report):
    report = lean_report
    assert isinstance(report, HardToVaryReport)
    assert report.verdict in {"hard-to-vary", "mixed", "easy-to-vary"}
    assert report.n_params > 0
    assert 0 < report.observable_dof <= report.rank <= report.n_params
    assert report.easy_to_vary_dim == report.n_params - report.observable_dof
    assert report.stiff_fraction == pytest.approx(report.observable_dof / report.n_params)
    assert report.rank + report.n_null == report.n_params
    assert 0 <= report.n_data_constrained <= report.n_params
    assert report.sloppiness_decades >= 0.0
    assert report.reach_ratio is not None and report.reach_ratio > 0.0

    singular = report.data_singular_values
    assert singular.shape == (report.n_params,)
    assert np.all(np.diff(singular) <= 1e-12), "singular values must be descending"


def test_over_parameterizing_enlarges_the_free_to_vary_subspace(lean_report, bloated_report):
    """More parameters, no more observable content: the epicycle signature."""
    assert bloated_report.n_params > lean_report.n_params
    assert bloated_report.easy_to_vary_dim > lean_report.easy_to_vary_dim
    assert bloated_report.stiff_fraction < lean_report.stiff_fraction
    assert bloated_report.sloppiness_decades > lean_report.sloppiness_decades


def test_the_bloated_fit_is_not_certified_hard_to_vary(bloated_report):
    assert bloated_report.verdict != "hard-to-vary"
    assert bloated_report.notes


def test_reach_is_measured_off_the_tested_domain(lean_report):
    """The posterior band grows once it leaves the data; that growth is reach."""
    assert lean_report.reach_ratio > 1.0
    assert any("off the tested domain" in note for note in lean_report.notes)


def test_reach_is_unset_when_no_extended_cloud_is_given(lean_sister):
    report = hard_to_vary_report(lean_sister, ANCHOR)
    assert report.reach_ratio is None
    assert not any("off the tested domain" in note for note in report.notes)


def test_epsilon_controls_the_observable_dimension(lean_sister, lean_report):
    coarse = hard_to_vary_report(lean_sister, ANCHOR, epsilon=0.5)
    fine = hard_to_vary_report(lean_sister, ANCHOR, epsilon=1e-9)
    assert coarse.observable_dof <= lean_report.observable_dof <= fine.observable_dof


def test_rel_floor_controls_the_data_constrained_count(lean_sister, lean_report):
    strict = hard_to_vary_report(lean_sister, ANCHOR, rel_floor=1e-1)
    loose = hard_to_vary_report(lean_sister, ANCHOR, rel_floor=1e-12)
    assert strict.n_data_constrained <= loose.n_data_constrained
    assert loose.n_data_constrained <= lean_report.n_params


def test_verdict_thresholds_are_arguments_not_hard_coded(lean_sister):
    forced_easy = hard_to_vary_report(lean_sister, ANCHOR, extended_points=EXTENDED,
                                      reach_hi=1.0)
    assert forced_easy.verdict == "easy-to-vary"
    permissive = hard_to_vary_report(lean_sister, ANCHOR, extended_points=EXTENDED,
                                     stiff_hi=0.0, reach_ok=1e30, reach_hi=1e30)
    assert permissive.verdict == "hard-to-vary"


def test_report_round_trips_through_json(lean_report):
    payload = lean_report.to_dict()
    restored = json.loads(json.dumps(payload))
    assert restored["verdict"] == lean_report.verdict
    assert restored["n_params"] == lean_report.n_params
    assert len(restored["data_singular_values"]) == lean_report.n_params
    assert isinstance(restored["notes"], list)


def test_a_single_query_point_is_accepted(lean_sister):
    """``Xq`` is passed through ``atleast_2d``; a bare row must not crash."""
    report = hard_to_vary_report(lean_sister, np.array([0.25]))
    assert report.observable_dof >= 1
