# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Validate and aggregate clean Poisson2d-C MFS-reachability runs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

EXPECTED_SEEDS = (7, 42, 123, 314, 2025)
CONFIG_KEYS = (
    "segments",
    "segment_width",
    "parameter_count",
    "model_scale",
    "lm_epochs",
    "train_points",
    "validation_points",
    "test_points",
    "boundary_training_points",
    "boundary_layer_fraction",
    "training_coordinates",
    "training_values",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sample_statistics(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sample_standard_deviation": statistics.stdev(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def main() -> int:
    args = parse_args()
    runs = [json.loads(path.read_text()) for path in args.inputs]
    if len(runs) != len(EXPECTED_SEEDS):
        raise ValueError(f"Expected exactly {len(EXPECTED_SEEDS)} runs.")
    runs.sort(key=lambda run: int(run["config"]["seed"]))
    seeds = tuple(int(run["config"]["seed"]) for run in runs)
    if seeds != EXPECTED_SEEDS:
        raise ValueError(f"Expected seeds {EXPECTED_SEEDS}, got {seeds}.")

    baseline = runs[0]
    expected_config = {key: baseline["config"].get(key, 0) for key in CONFIG_KEYS}
    oracle_hash = baseline["oracle"]["coefficient_hash"]
    rows = []
    for run in runs:
        config = {key: run["config"].get(key, 0) for key in CONFIG_KEYS}
        if config != expected_config:
            raise ValueError("Runs do not share one frozen configuration.")
        if run["oracle"]["coefficient_hash"] != oracle_hash:
            raise ValueError("Runs do not share the certified MFS oracle.")
        if run["official_reference_loaded_during_training_or_selection"]:
            raise ValueError("An input run loaded the official reference too early.")
        overlaps = run["clouds"]
        if any(overlaps[key] for key in ("train_validation", "train_test", "validation_test")):
            raise ValueError("An input run contains overlapping point clouds.")
        selected = run["selected"]
        rows.append(
            {
                "seed": int(run["config"]["seed"]),
                "validation_oracle_l2re": float(selected["validation_oracle"]["l2re"]),
                "untouched_test_oracle_l2re": float(selected["test_oracle"]["l2re"]),
                "official_mesh_l2re_after_reveal": float(selected["official_mesh"]["l2re"]),
                "selected_iteration": int(run["optimization"]["selected_iteration"]),
                "parameter_hash": selected["parameter_hash"],
            }
        )

    target = float(baseline["target_l2re"])
    population = [row["untouched_test_oracle_l2re"] for row in rows]
    official = [row["official_mesh_l2re_after_reveal"] for row in rows]
    population_stats = sample_statistics(population)
    official_stats = sample_statistics(official)
    population_stats.update(
        {
            "pass_count": sum(value <= target for value in population),
            "pass_fraction": sum(value <= target for value in population) / len(population),
            "mean_ratio_to_target": population_stats["mean"] / target,
        }
    )
    official_stats.update(
        {
            "pass_count": sum(value <= target for value in official),
            "pass_fraction": sum(value <= target for value in official) / len(official),
            "mean_ratio_to_target": official_stats["mean"] / target,
        }
    )
    payload = {
        "case_name": baseline["case_name"],
        "experiment": "five-seed independent-MFS-supervised representation reachability",
        "not_a_pinn_result": True,
        "target_l2re": target,
        "comparison_distribution_changed": True,
        "official_reference_loaded_during_training_or_selection": False,
        "seeds": list(EXPECTED_SEEDS),
        "frozen_config": expected_config,
        "oracle": {
            "coefficient_hash": oracle_hash,
            "boundary_check": baseline["oracle"]["boundary_check"],
            "oracle_vs_official_l2re": baseline["oracle"]["oracle_vs_official_l2re"],
        },
        "runs": rows,
        "independent_population_test": population_stats,
        "official_mesh_after_reveal": official_stats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        "[Poisson2d-C aggregate] "
        f"population={population_stats['mean']:.9g}+-"
        f"{population_stats['sample_standard_deviation']:.9g} "
        f"({population_stats['pass_count']}/{len(rows)} pass), "
        f"official={official_stats['mean']:.9g}+-"
        f"{official_stats['sample_standard_deviation']:.9g}"
    )
    print(f"[Poisson2d-C aggregate] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
