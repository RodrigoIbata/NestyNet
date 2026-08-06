# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[1]


@dataclass(frozen=True)
class CaseSpec:
    case_name: str
    script_name: str
    env_prefix: str
    primary_metric: str
    headline_metrics: tuple[str, ...] = ()

    @property
    def slug(self) -> str:
        return Path(self.script_name).stem

    @property
    def script_path(self) -> Path:
        return (EXAMPLE_DIR / self.script_name).resolve()

    @property
    def summary_path(self) -> Path:
        return (EXAMPLE_DIR / f"{self.slug}_summary.json").resolve()


CASE_SPECS: tuple[CaseSpec, ...] = (
    CaseSpec(
        case_name="Burgers1d",
        script_name="burgers1d.py",
        env_prefix="PINNACLE_BURGERS",
        primary_metric="mean_l2re_snapshots",
        headline_metrics=("mean_l2re_snapshots", "boundary_rmse", "initial_rmse"),
    ),
    CaseSpec(
        case_name="Burgers2d",
        script_name="burgers2d.py",
        env_prefix="PINNACLE_BURGERS2D",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_l2re_u", "validation_l2re_v", "validation_rmse"),
    ),
    CaseSpec(
        case_name="GS",
        script_name="gray_scott.py",
        env_prefix="PINNACLE_GS",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_l2re_u", "validation_l2re_v", "validation_rmse"),
    ),
    CaseSpec(
        case_name="Heat2d-CG",
        script_name="heat2d_cg.py",
        env_prefix="PINNACLE_HEAT2D_CG",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "final_time_l2re", "validation_rmse"),
    ),
    CaseSpec(
        case_name="Heat2d-LT",
        script_name="heat2d_lt.py",
        env_prefix="PINNACLE_HEAT2D_LT",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "final_time_l2re", "validation_rmse"),
    ),
    CaseSpec(
        case_name="Heat2d-MS",
        script_name="heat2d_ms.py",
        env_prefix="PINNACLE_HEAT2D_MS",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "final_time_rmse"),
    ),
    CaseSpec(
        case_name="Heat2d-VC",
        script_name="heat2d_vc.py",
        env_prefix="PINNACLE_HEAT2D_VC",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "final_time_rmse"),
    ),
    CaseSpec(
        case_name="HInv",
        script_name="heat_inverse.py",
        env_prefix="PINNACLE_HINV",
        primary_metric="state_validation_l2re",
        headline_metrics=("state_validation_l2re", "coefficient_validation_l2re", "observation_rmse_clean"),
    ),
    CaseSpec(
        case_name="HNd",
        script_name="heat_nd.py",
        env_prefix="PINNACLE_HEAT_ND",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "bc_rmse", "ic_rmse"),
    ),
    CaseSpec(
        case_name="KS",
        script_name="kuramoto_sivashinsky.py",
        env_prefix="PINNACLE_KS",
        primary_metric="mean_l2re_snapshots",
        headline_metrics=("mean_l2re_snapshots",),
    ),
    CaseSpec(
        case_name="NS2d-C",
        script_name="ns2d_c.py",
        env_prefix="PINNACLE_NS2D_C",
        primary_metric="validation_joint_l2re",
        headline_metrics=("validation_joint_l2re", "validation_velocity_l2re", "validation_pressure_l2re"),
    ),
    CaseSpec(
        case_name="NS2d-CG",
        script_name="ns2d_cg.py",
        env_prefix="PINNACLE_NS2D_CG",
        primary_metric="validation_joint_l2re",
        headline_metrics=("validation_joint_l2re", "validation_velocity_l2re", "validation_pressure_l2re"),
    ),
    CaseSpec(
        case_name="NS2d-LT",
        script_name="ns2d_lt.py",
        env_prefix="PINNACLE_NS2D_LT",
        primary_metric="validation_joint_l2re",
        headline_metrics=("validation_joint_l2re", "validation_velocity_l2re", "validation_pressure_l2re"),
    ),
    CaseSpec(
        case_name="PInv",
        script_name="poisson_inverse.py",
        env_prefix="PINNACLE_PINV",
        primary_metric="state_validation_l2re",
        headline_metrics=("state_validation_l2re", "coefficient_validation_l2re", "observation_rmse_clean"),
    ),
    CaseSpec(
        case_name="PNd",
        script_name="poisson_nd.py",
        env_prefix="PINNACLE_POISSON_ND",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "boundary_rmse"),
    ),
    CaseSpec(
        case_name="Poisson2d-C",
        script_name="poisson2d_c.py",
        env_prefix="PINNACLE_POISSON2D_C",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "boundary_rmse"),
    ),
    CaseSpec(
        case_name="Poisson2d-CG",
        script_name="poisson2d_cg.py",
        env_prefix="PINNACLE_POISSON2D_CG",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "boundary_rmse"),
    ),
    CaseSpec(
        case_name="Poisson2d-MS",
        script_name="poisson2d_ms.py",
        env_prefix="PINNACLE_POISSON2D_MS",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "boundary_rmse"),
    ),
    CaseSpec(
        case_name="Poisson3d-CG",
        script_name="poisson3d_cg.py",
        env_prefix="PINNACLE_POISSON3D_CG",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse"),
    ),
    CaseSpec(
        case_name="Wave1d-C",
        script_name="wave1d_c.py",
        env_prefix="PINNACLE_WAVE1D_C",
        primary_metric="grid_l2re",
        headline_metrics=("grid_l2re", "grid_rmse", "u0_rmse", "ut0_rmse"),
    ),
    CaseSpec(
        case_name="Wave2d-CG",
        script_name="wave2d_cg.py",
        env_prefix="PINNACLE_WAVE2D_CG",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "late_time_rmse"),
    ),
    CaseSpec(
        case_name="Wave2d-MS",
        script_name="wave2d_ms.py",
        env_prefix="PINNACLE_WAVE2D_MS",
        primary_metric="validation_l2re",
        headline_metrics=("validation_l2re", "validation_rmse", "late_time_rmse"),
    ),
)


PROFILE_OVERRIDES: dict[str, dict[str, str]] = {
    "full": {},
    "dev": {
        "EPOCHS": "5",
        "PRINT_EVERY": "1",
        "WARMUP_EPOCHS": "0",
        "COLL": "128",
        "N_BC": "64",
        "N_IC": "64",
        "N_VAL": "256",
        "EVAL_NT": "24",
        "GRID_N": "40",
        "GRID_NT": "24",
        "WARMUP_POINTS": "96",
        "WARMUP_GRID_N": "10",
        "N_OUTER_EDGE": "12",
        "N_PER_CIRCLE": "24",
    },
    "smoke": {
        "EPOCHS": "1",
        "PRINT_EVERY": "1",
        "WARMUP_EPOCHS": "0",
        "COLL": "64",
        "N_BC": "32",
        "N_IC": "32",
        "N_VAL": "128",
        "EVAL_NT": "16",
        "GRID_N": "32",
        "GRID_NT": "16",
        "WARMUP_POINTS": "64",
        "WARMUP_GRID_N": "8",
        "N_OUTER_EDGE": "8",
        "N_PER_CIRCLE": "16",
    },
}


def profile_env(prefix: str, profile: str, *, plots: bool) -> dict[str, str]:
    env = {f"{prefix}_PLOTS": "1" if plots else "0"}
    for suffix, value in PROFILE_OVERRIDES[profile].items():
        env[f"{prefix}_{suffix}"] = value
    return env


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def case_lookup() -> dict[str, CaseSpec]:
    mapping: dict[str, CaseSpec] = {}
    for spec in CASE_SPECS:
        aliases = {
            spec.case_name,
            spec.slug,
            spec.script_name,
            spec.case_name.replace("-", "_"),
            spec.case_name.replace("-", ""),
        }
        for alias in aliases:
            mapping[_normalize_token(alias)] = spec
    return mapping


def resolve_cases(requested: list[str]) -> list[CaseSpec]:
    if not requested or any(_normalize_token(item) == "all" for item in requested):
        return list(CASE_SPECS)
    lookup = case_lookup()
    out: list[CaseSpec] = []
    seen: set[str] = set()
    for item in requested:
        key = _normalize_token(item)
        if key not in lookup:
            valid = ", ".join(spec.case_name for spec in CASE_SPECS)
            raise KeyError(f"Unknown PINNacle case {item!r}. Valid cases: {valid}")
        spec = lookup[key]
        if spec.case_name in seen:
            continue
        seen.add(spec.case_name)
        out.append(spec)
    return out
