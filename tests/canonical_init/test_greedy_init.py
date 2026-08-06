# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for canonical_init_greedy: full greedy initialisation end-to-end."""

import torch

from nestynet.default_setup import initialize_environment

from .conftest import DEVICE, SEED, compute_mse, make_model


def _make_target_data(Nx=1, Nout=1, N=500):
    """Generate nonlinear target data."""
    x = torch.linspace(-3, 3, N, device=DEVICE, dtype=torch.float64).unsqueeze(1)
    if Nx > 1:
        x = torch.randn(N, Nx, device=DEVICE, dtype=torch.float64)
    if Nout == 1:
        y = torch.sin(x[:, 0:1]) + 0.3 * x[:, 0:1] ** 2
    else:
        cols = []
        for o in range(Nout):
            cols.append(torch.sin((o + 1) * x[:, min(o, Nx - 1):min(o, Nx - 1) + 1]))
        y = torch.cat(cols, dim=1)
    return x, y


def test_mse_monotonic_decrease():
    """objective_post <= objective_pre per segment in metrics."""
    initialize_environment(SEED)
    x, y = _make_target_data(Nx=2, N=500)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(6)), collect_metrics=True
    )
    metrics = info["_canonical_metrics"]
    for row in metrics["segments"]:
        assert row["objective_after"] <= row["objective_before"] + 1e-9, (
            f"Seg {row['segment']}: objective_after={row['objective_after']:.6e} > "
            f"objective_before={row['objective_before']:.6e}"
        )


def test_metrics_structure():
    """All expected keys present in _canonical_metrics."""
    initialize_environment(SEED)
    x, y = _make_target_data()
    model = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(4)), collect_metrics=True
    )
    assert "_canonical_metrics" in info, "Missing _canonical_metrics"
    m = info["_canonical_metrics"]

    expected_keys = {
        "weighted", "segments_requested", "affine_first", "objective_pre",
        "objective_post", "delta_total", "segment_count", "segments"
    }
    for k in expected_keys:
        assert k in m, f"Missing key '{k}' in _canonical_metrics"

    seg_keys = {
        "segment", "kind", "objective_before", "objective_after",
        "delta_s", "E_s", "E_s_per_output", "gate_rms_mean", "k_norm_mean"
    }
    for row in m["segments"]:
        for k in seg_keys:
            assert k in row, f"Missing key '{k}' in segment row"


def test_delta_s_non_negative():
    """Each delta_s >= -1e-9 (objective decrease per segment)."""
    initialize_environment(SEED)
    x, y = _make_target_data(Nx=2, N=500)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(6)), collect_metrics=True
    )
    for row in info["_canonical_metrics"]["segments"]:
        assert row["delta_s"] >= -1e-9, (
            f"Seg {row['segment']}: delta_s={row['delta_s']:.6e} is negative"
        )


def test_delta_total_consistent():
    """delta_total ~ sum(delta_s)."""
    initialize_environment(SEED)
    x, y = _make_target_data(Nx=2, N=500)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(6)), collect_metrics=True
    )
    m = info["_canonical_metrics"]
    sum_delta_s = sum(row["delta_s"] for row in m["segments"])
    err = abs(m["delta_total"] - sum_delta_s)
    rel = err / max(abs(m["delta_total"]), 1e-20)
    assert rel < 1e-6, (
        f"delta_total={m['delta_total']:.6e} != sum(delta_s)={sum_delta_s:.6e}, rel err={rel:.3e}"
    )


def test_segment_count_correct():
    """Matches requested number of segments."""
    initialize_environment(SEED)
    x, y = _make_target_data()
    n_seg = 5
    model = make_model(Nout=1, Nx=1, segments=n_seg, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(n_seg)), collect_metrics=True
    )
    m = info["_canonical_metrics"]
    assert m["segment_count"] == n_seg, (
        f"segment_count={m['segment_count']} != {n_seg}"
    )


def test_affine_first_true():
    """First segment kind='affine', rest kind='residual'."""
    initialize_environment(SEED)
    x, y = _make_target_data()
    model = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(4)), affine_first=True, collect_metrics=True
    )
    rows = info["_canonical_metrics"]["segments"]
    assert rows[0]["kind"] == "affine", f"First segment kind={rows[0]['kind']}, expected 'affine'"
    for row in rows[1:]:
        assert row["kind"] == "residual", f"Seg {row['segment']} kind={row['kind']}, expected 'residual'"


def test_affine_first_false():
    """All segments kind='residual' when affine_first=False."""
    initialize_environment(SEED)
    x, y = _make_target_data()
    model = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(4)), affine_first=False, collect_metrics=True
    )
    for row in info["_canonical_metrics"]["segments"]:
        assert row["kind"] == "residual", (
            f"Seg {row['segment']} kind={row['kind']}, expected 'residual'"
        )


def test_without_metrics():
    """collect_metrics=False -> no _canonical_metrics key, still works."""
    initialize_environment(SEED)
    x, y = _make_target_data()
    model = make_model(Nout=1, Nx=1, segments=4, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(4)), collect_metrics=False
    )
    assert "_canonical_metrics" not in info, "_canonical_metrics should not be present"
    mse = compute_mse(model, x, y)
    assert mse < 10.0, f"MSE suspiciously high after greedy init: {mse:.3e}"


def test_E_s_non_negative():
    """Energy proxy E_s >= 0 for all segments."""
    initialize_environment(SEED)
    x, y = _make_target_data(Nx=2, N=500)
    model = make_model(Nout=1, Nx=2, segments=6, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(6)), collect_metrics=True
    )
    for row in info["_canonical_metrics"]["segments"]:
        assert row["E_s"] >= 0.0, f"Seg {row['segment']}: E_s={row['E_s']:.6e} < 0"


def test_multi_output():
    """Nout=3, metrics include correct per-output energies."""
    initialize_environment(SEED)
    Nout = 3
    x, y = _make_target_data(Nx=2, Nout=Nout, N=500)
    model = make_model(Nout=Nout, Nx=2, segments=6, seg_width=1)
    info = model.base_model.canonical_init_greedy(
        x, y, segments=list(range(6)), collect_metrics=True
    )
    for row in info["_canonical_metrics"]["segments"]:
        assert len(row["E_s_per_output"]) == Nout, (
            f"E_s_per_output length {len(row['E_s_per_output'])} != {Nout}"
        )
        for o, e in enumerate(row["E_s_per_output"]):
            assert e >= 0.0, f"Seg {row['segment']}, output {o}: E_s_per_output={e:.6e} < 0"
