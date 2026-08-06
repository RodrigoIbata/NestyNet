#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
"""Validate the curated PINNacle result inventory shipped with NestyNet."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterator

import torch

REFERENCE_FILES = (
    "reference_reachability_burgers2d_dual_fourier4_h24_s4w6_n16384_5seed.json",
    "reference_reachability_gs_fourier_strict_s16w2_5seed.json",
    "reference_reachability_heat2d_cg_fourier_interp_s16w2_5seed.json",
    "reference_reachability_heat2d_lt_fourier_s16w2_5seed.json",
    "reference_reachability_heat2d_vc_fourier_s16w2_5seed.json",
    "reference_reachability_ks_fourier_s16w2_5seed.json",
    "reference_reachability_ns2d_c_raw_s32w3_n6144_5seed.json",
    "reference_reachability_ns2d_cg_raw_s32w3_5seed.json",
    "reference_reachability_ns2d_lt_raw_point_s32w3_5seed.json",
    "reference_reachability_poisson2d_cg_fourier_s16w2_n2048_5seed.json",
    "reference_reachability_poisson2d_ms_raw_s24w3_5seed.json",
    "reference_reachability_poisson3d_cg_raw_s24w3_5seed.json",
    "reference_reachability_wave2d_cg_raw_s24w3_5seed.json",
)
ORACLE_FILES = (
    "oracle_reachability_burgers1d_raw_s24w3_5seed.json",
    "oracle_reachability_heat2d_ms_fourier_s16w2_5seed.json",
    "oracle_reachability_hinv_raw_s16w2_5seed.json",
    "oracle_reachability_pinv_raw_s16w2_5seed.json",
    "oracle_reachability_wave1d_c_sobolev2_warm_s24_5seed.json",
    "oracle_reachability_wave1d_c_value_s24_5seed.json",
    "oracle_reachability_wave2d_ms_fourier_s24w3_5seed.json",
)
POISSON_FILES = (
    "poisson2d_c_oracle_reachability_s24_5seed.json",
    "poisson2d_c_oracle_reachability_seed42.json",
)
AGGREGATE_FILES = REFERENCE_FILES + ORACLE_FILES + POISSON_FILES
SUPPORT_FILES = (
    "burgers2d_reachability_diagnostics.json",
    "result_schema.json",
)
PUBLIC_ROOT_JSONS = frozenset(AGGREGATE_FILES + SUPPORT_FILES)
PAPER_RESULT_JSONS = (
    "hnd_seed42_scale009_officialcounts_static_coll16384_adam300_lm1500.json",
    "hnd_seed42_scale009_officialcounts_static_coll16384_adam300_lm1500_official_multidraw.json",
    "pnd_seed123_postfix.json",
    "pnd_seed314159_postfix.json",
    "pnd_seed42_postfix.json",
)
PAPER_RESULT_CHECKPOINT = (
    "hnd_seed42_scale009_officialcounts_static_coll16384_adam300_lm1500.pt"
)
EXPECTED_CASES = frozenset(
    {
        "Burgers1d",
        "Burgers2d",
        "GS",
        "HInv",
        "Heat2d-CG",
        "Heat2d-LT",
        "Heat2d-MS",
        "Heat2d-VC",
        "KS",
        "NS2d-C",
        "NS2d-CG",
        "NS2d-LT",
        "PInv",
        "Poisson2d-C",
        "Poisson2d-CG",
        "Poisson2d-MS",
        "Poisson3d-CG",
        "Wave1d-C",
        "Wave2d-CG",
        "Wave2d-MS",
    }
)
EXPECTED_SEED_SETS = (
    [7, 42, 123, 314, 2025],
    [7, 42, 123, 314, 2718],
)
WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
HEX16 = re.compile(r"^[0-9a-f]{16}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="NestyNet repository or staged release root",
    )
    parser.add_argument(
        "--release-tree",
        action="store_true",
        help="require the exact public root-JSON inventory",
    )
    return parser.parse_args()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not load strict JSON {path}: {exc}") from exc


def _walk_strings(value: Any, location: str = "$") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield f"{location} (key)", str(key)
            yield from _walk_strings(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_strings(child, f"{location}[{index}]")
    elif isinstance(value, str):
        yield location, value


def _assert_portable_and_finite(path: Path, payload: Any) -> None:
    for location, value in _walk_strings(payload):
        if value.startswith(("/", "~/")) or WINDOWS_ABSOLUTE.match(value):
            raise ValueError(f"absolute path in {path} at {location}: {value}")

    def visit(value: Any, location: str = "$") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{location}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{location}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite number in {path} at {location}")

    visit(payload)


def _validate_seed_aggregate(path: Path, payload: dict[str, Any]) -> str:
    if payload.get("not_a_pinn_result") is not True:
        raise ValueError(f"{path} is not labelled not_a_pinn_result")
    if payload.get("seed_count") != 5 or payload.get("seeds") not in EXPECTED_SEED_SETS:
        raise ValueError(f"{path} does not contain the declared five-seed protocol")
    if payload.get("pass_count") != 5 or payload.get("all_pass") is not True:
        raise ValueError(f"{path} does not record five successful runs")
    input_hashes = payload.get("input_hashes")
    if not isinstance(input_hashes, dict) or len(input_hashes) != 5:
        raise ValueError(f"{path} must contain five input hashes")
    for input_name, digest in input_hashes.items():
        if Path(input_name).name != input_name or not HEX16.fullmatch(str(digest)):
            raise ValueError(f"non-portable or invalid input hash in {path}: {input_name}")
    return str(payload.get("case_name"))


def validate(root: Path, *, release_tree: bool) -> None:
    pinnacle = root / "examples" / "PINNacle"
    if not pinnacle.is_dir():
        raise ValueError(f"PINNacle directory is missing: {pinnacle}")

    if release_tree:
        observed = {path.name for path in pinnacle.glob("*.json")}
        if observed != PUBLIC_ROOT_JSONS:
            missing = sorted(PUBLIC_ROOT_JSONS - observed)
            extra = sorted(observed - PUBLIC_ROOT_JSONS)
            raise ValueError(
                f"public PINNacle root JSON inventory mismatch; missing={missing}, extra={extra}"
            )

    payloads: dict[str, Any] = {}
    for name in AGGREGATE_FILES + SUPPORT_FILES:
        path = pinnacle / name
        payload = _load(path)
        _assert_portable_and_finite(path, payload)
        payloads[name] = payload
    for name in PAPER_RESULT_JSONS:
        path = pinnacle / "paper_results" / name
        payload = _load(path)
        _assert_portable_and_finite(path, payload)
    checkpoint_path = pinnacle / "paper_results" / PAPER_RESULT_CHECKPOINT
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"could not load HNd checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model_state_dict"), dict
    ):
        raise ValueError(f"HNd checkpoint has no model state: {checkpoint_path}")
    _assert_portable_and_finite(checkpoint_path, checkpoint)

    cases = {
        _validate_seed_aggregate(pinnacle / name, payloads[name])
        for name in REFERENCE_FILES + ORACLE_FILES
    }

    five_seed = payloads[POISSON_FILES[0]]
    seed42 = payloads[POISSON_FILES[1]]
    for name, payload in zip(POISSON_FILES, (five_seed, seed42)):
        if payload.get("not_a_pinn_result") is not True:
            raise ValueError(f"{pinnacle / name} is not labelled not_a_pinn_result")
        if payload.get("case_name") != "Poisson2d-C":
            raise ValueError(f"{pinnacle / name} has the wrong case name")
    if five_seed.get("seeds") != EXPECTED_SEED_SETS[0]:
        raise ValueError("Poisson2d-C aggregate does not contain the declared seeds")
    if five_seed.get("independent_population_test", {}).get("pass_count") != 4:
        raise ValueError("Poisson2d-C aggregate does not record its four passes")
    if seed42.get("seed") != 42 or seed42.get("passed_independent_population_target") is not True:
        raise ValueError("Poisson2d-C seed-42 result does not record its successful target")
    cases.add("Poisson2d-C")

    diagnostics = payloads[SUPPORT_FILES[0]]
    if (
        diagnostics.get("case_name") != "Burgers2d"
        or diagnostics.get("not_a_pinn_result") is not True
    ):
        raise ValueError("Burgers2d diagnostics are missing their case or result label")
    schema = payloads[SUPPORT_FILES[1]]
    if schema.get("type") != "object" or not schema.get("required"):
        raise ValueError("PINNacle result schema is incomplete")

    if cases != EXPECTED_CASES:
        raise ValueError(
            "supervised PINNacle case inventory mismatch; "
            f"missing={sorted(EXPECTED_CASES - cases)}, "
            f"extra={sorted(cases - EXPECTED_CASES)}"
        )


def main() -> int:
    args = parse_args()
    validate(args.root.resolve(), release_tree=args.release_tree)
    print("Validated 22 supervised PINNacle result aggregates covering 20 cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
