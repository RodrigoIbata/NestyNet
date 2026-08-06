# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Certify the boundary-derived MFS oracle used for Poisson2d-C reachability."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from poisson2d_c_oracle import CIRCLES, MFSConfig, Poisson2DCMFSOracle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-points", type=int, default=8192)
    parser.add_argument("--boundary-points-per-component", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--maximum-boundary-error", type=float, default=1.0e-8)
    parser.add_argument("--maximum-reference-l2re", type=float, default=5.0e-5)
    return parser.parse_args()


def domain_points(count: int, seed: int) -> np.ndarray:
    if int(count) <= 0:
        raise ValueError("test-points must be positive.")
    rng = np.random.default_rng(int(seed))
    pieces: list[np.ndarray] = []
    kept = 0
    while kept < int(count):
        trial = rng.uniform(-0.5, 0.5, size=(max(1024, 2 * (count - kept)), 2))
        mask = np.ones(len(trial), dtype=bool)
        for center_x, center_y, radius in CIRCLES:
            mask &= (
                (trial[:, 0] - center_x) ** 2
                + (trial[:, 1] - center_y) ** 2
                > radius**2
            )
        accepted = trial[mask][: count - kept]
        pieces.append(accepted)
        kept += len(accepted)
    return np.ascontiguousarray(np.vstack(pieces), dtype=np.float64)


def relative_l2(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(prediction - target) / np.linalg.norm(target))


def count_config(outer: int) -> MFSConfig:
    inner = outer // 4
    return MFSConfig(
        outer_source_count=outer,
        inner_source_count_per_hole=inner,
        outer_collocation_per_edge=outer,
        inner_collocation_per_hole=4 * inner,
    )


def main() -> int:
    args = parse_args()
    if args.boundary_points_per_component <= 0:
        raise ValueError("boundary-points-per-component must be positive.")
    if args.maximum_boundary_error <= 0.0 or args.maximum_reference_l2re <= 0.0:
        raise ValueError("Acceptance thresholds must be positive.")

    points = domain_points(args.test_points, args.seed)
    reference_config = count_config(360)
    reference = Poisson2DCMFSOracle(reference_config)
    reference_values = reference.evaluate_numpy(points)

    default = MFSConfig()
    configurations: list[tuple[str, MFSConfig]] = [
        (f"count_{outer}", count_config(outer))
        for outer in (120, 180, 240, 300)
    ]
    configurations.extend(
        (
            label,
            replace(default, outer_source_radius=outer_radius, inner_source_radius=inner_radius),
        )
        for label, outer_radius, inner_radius in (
            ("offset_near", 0.72, 0.085),
            ("offset_default", 0.75, 0.07),
            ("offset_far", 0.80, 0.05),
        )
    )

    runs = []
    for label, config in configurations:
        oracle = Poisson2DCMFSOracle(config)
        certificate = oracle.maximum_principle_certificate(
            points_per_component=args.boundary_points_per_component
        )
        comparison = relative_l2(oracle.evaluate_numpy(points), reference_values)
        accepted = bool(
            certificate["sampled_interior_linf_bound"] <= args.maximum_boundary_error
            and comparison <= args.maximum_reference_l2re
        )
        entry = {
            "label": label,
            "config": asdict(config),
            "coefficient_hash": oracle.coefficient_hash,
            "solve": oracle.solve_diagnostics(),
            "certificate": certificate,
            "relative_l2_to_high_resolution_reference": comparison,
            "accepted": accepted,
        }
        runs.append(entry)
        print(
            f"[{label}] boundary_max={certificate['sampled_interior_linf_bound']:.3e} "
            f"reference_l2={comparison:.3e} accepted={accepted}"
        )

    default_run = next(run for run in runs if run["label"] == "offset_default")
    passed = bool(default_run["accepted"])
    payload = {
        "experiment": "Poisson2d-C MFS oracle certification",
        "uses_official_reference_values": False,
        "passed": passed,
        "acceptance": {
            "maximum_sampled_boundary_error": float(args.maximum_boundary_error),
            "maximum_relative_l2_to_high_resolution_reference": float(
                args.maximum_reference_l2re
            ),
            "required_run": "offset_default",
        },
        "test_cloud": {
            "point_count": int(len(points)),
            "seed": int(args.seed),
        },
        "high_resolution_reference": {
            "config": asdict(reference_config),
            "coefficient_hash": reference.coefficient_hash,
            "solve": reference.solve_diagnostics(),
            "certificate": reference.maximum_principle_certificate(
                points_per_component=args.boundary_points_per_component
            ),
        },
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"[certification] passed={passed}; wrote {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
