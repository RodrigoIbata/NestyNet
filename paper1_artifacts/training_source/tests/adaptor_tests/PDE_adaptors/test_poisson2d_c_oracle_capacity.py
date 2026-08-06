# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "examples" / "PINNacle"
ORACLE_PATH = EXAMPLE_DIR / "poisson2d_c_oracle.py"
CASE_PATH = EXAMPLE_DIR / "poisson2d_c.py"
RUNNER_PATH = EXAMPLE_DIR / "run_poisson2d_c_oracle_capacity.py"
SUMMARY_PATH = EXAMPLE_DIR / "summarize_poisson2d_c_oracle_reachability.py"


def _load(path: Path, prefix: str):
    name = f"{prefix}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_case(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    settings = {
        "PINNACLE_POISSON2D_C_PLOTS": "0",
        "PINNACLE_POISSON2D_C_HARD_BC": "1",
        "PINNACLE_POISSON2D_C_HARD_BC_ZERO_CORRECTION_INIT": "1",
        "PINNACLE_POISSON2D_C_NUM_SEGMENTS": "2",
        "PINNACLE_POISSON2D_C_MODEL_SCALE": "0.1",
        "PINNACLE_POISSON2D_C_COLL": "32",
        "PINNACLE_POISSON2D_C_N_BC": "0",
        "PINNACLE_POISSON2D_C_N_OUTER_EDGE": "8",
        "PINNACLE_POISSON2D_C_N_PER_CIRCLE": "8",
        "PINNACLE_POISSON2D_C_N_VAL": "64",
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT": "0",
        "PINNACLE_POISSON2D_C_PHYSICS_CANONICAL_INIT": "0",
        "PINNACLE_POISSON2D_C_SEED": "42",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    return _load(CASE_PATH, "poisson_oracle_case")


def test_mfs_oracle_is_boundary_accurate_d4_symmetric_and_matches_reference(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    oracle_module = _load(ORACLE_PATH, "poisson_oracle")
    oracle = oracle_module.Poisson2DCMFSOracle()
    diagnostics = oracle.boundary_error(points_per_component=64)

    assert diagnostics["max_abs"] < 2.0e-8
    assert diagnostics["rms"] < 1.0e-8
    points = np.asarray([[0.11, 0.04], [-0.17, 0.23]], dtype=np.float64)
    rotated = np.column_stack((-points[:, 1], points[:, 0]))
    assert np.allclose(
        oracle.evaluate_numpy(points),
        oracle.evaluate_numpy(rotated),
        rtol=0.0,
        atol=2.0e-12,
    )

    from official_assets import load_official_ref_array

    try:
        reference = load_official_ref_array("poisson1_cg_data.dat").astype(np.float64)
    except FileNotFoundError as exc:
        pytest.skip(f"official PINNacle reference unavailable: {exc}")
    prediction = oracle.evaluate_numpy(reference[:, :2])[:, 0]
    l2re = np.linalg.norm(prediction - reference[:, 2]) / np.linalg.norm(reference[:, 2])
    assert l2re < 5.0e-5


def test_mfs_oracle_reports_source_clearance_conditioning_and_certificate(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    oracle_module = _load(ORACLE_PATH, "poisson_oracle_certificate")
    oracle = oracle_module.Poisson2DCMFSOracle()

    geometry = oracle.source_geometry_diagnostics()
    solve = oracle.solve_diagnostics()
    certificate = oracle.maximum_principle_certificate(points_per_component=64)

    assert geometry["all_sources_outside_physical_domain"] is True
    assert geometry["minimum_domain_clearance"] > 0.0
    assert solve["rank"] <= solve["column_count"]
    assert solve["retained_condition_number"] >= 1.0
    assert solve["coefficient_l2"] > 0.0
    assert certificate["applicable"] is True
    assert certificate["sampled_interior_linf_bound"] < 2.0e-8


def test_mfs_oracle_rejects_sources_inside_physical_domain(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    oracle_module = _load(ORACLE_PATH, "poisson_oracle_invalid")

    with pytest.raises(ValueError, match="outside the square"):
        oracle_module.Poisson2DCMFSOracle(
            oracle_module.MFSConfig(outer_source_radius=0.7)
        )
    with pytest.raises(ValueError, match="strictly inside its hole"):
        oracle_module.Poisson2DCMFSOracle(
            oracle_module.MFSConfig(inner_source_radius=0.1)
        )


def test_poisson_oracle_summary_uses_sample_dispersion():
    summary = _load(SUMMARY_PATH, "poisson_oracle_summary")
    report = summary.sample_statistics([1.0, 2.0, 3.0, 4.0, 5.0])

    assert report == {
        "mean": 3.0,
        "sample_standard_deviation": pytest.approx(np.sqrt(2.5)),
        "median": 3.0,
        "minimum": 1.0,
        "maximum": 5.0,
    }


def test_amplitude_only_oracle_start_preserves_nonlinear_geometry(monkeypatch):
    case = _load_case(monkeypatch)
    runner = _load(RUNNER_PATH, "poisson_oracle_runner")
    oracle_module = _load(ORACLE_PATH, "poisson_oracle")
    oracle = oracle_module.Poisson2DCMFSOracle()
    points = case.seeded_d4_domain_points(64, stream=405, sampler="sobol")
    target = oracle.evaluate(points)
    before = runner.physical_metrics(case, points, target)
    nonlinear_before = {
        name: parameter.detach().clone()
        for name, parameter in case.model.named_parameters()
        if "b_fit" in name or "K_fit" in name
    }

    report = runner.amplitude_only_initialize(case, points, target, rcond=1.0e-2)
    after = runner.physical_metrics(case, points, target)

    assert report["amplitude_count"] == 4
    assert report["mapping_max_abs"] < 1.0e-12
    assert after["l2re"] < before["l2re"]
    for name, parameter in case.model.named_parameters():
        if name in nonlinear_before:
            assert torch.equal(parameter, nonlinear_before[name])


def test_correction_sigma_is_exactly_physical_value_weighting(monkeypatch):
    case = _load_case(monkeypatch)
    oracle_module = _load(ORACLE_PATH, "poisson_oracle")
    oracle = oracle_module.Poisson2DCMFSOracle()
    points = case.seeded_d4_domain_points(64, stream=406, sampler="sobol")
    target = oracle.evaluate(points)
    geometry = case.hard_bc_lifting_values(points)
    raw = case.seg_adapt.forward(points)
    physical = geometry["g"] + geometry["phi"] * raw
    correction_target = (target - geometry["g"]) / geometry["phi"]
    sigma = 1.0 / geometry["phi"]
    weighted_correction_residual = (correction_target - raw) / sigma

    assert torch.allclose(
        weighted_correction_residual.square().mean(),
        (target - physical).square().mean(),
        rtol=2.0e-13,
        atol=2.0e-15,
    )
