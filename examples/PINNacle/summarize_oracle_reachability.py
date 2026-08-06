# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
"""Aggregate like-for-like oracle-reachability JSON runs across seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

METRICS = (
    ("value", "l2re"),
    ("gradient", "l2re"),
    ("hessian_diagonal", "l2re"),
    ("pde", "normalized_rms"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _summary(values: list[float]) -> dict[str, float | list[float]]:
    return {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "range": [min(values), max(values)],
    }


def main() -> int:
    args = parse_args()
    records = []
    input_hashes = {}
    for path in args.inputs:
        raw = path.read_bytes()
        input_key = path.name
        if input_key in input_hashes:
            raise ValueError(
                "input basenames must be unique for portable provenance: "
                f"{input_key}"
            )
        input_hashes[input_key] = hashlib.sha256(raw).hexdigest()[:16]
        records.append(json.loads(raw))
    if not records:
        raise ValueError("at least one input is required")

    first = records[0]
    signature = {
        "case_name": first["case_name"],
        "experiment": first["experiment"],
        "not_an_independent_oracle": first.get("not_an_independent_oracle", False),
        "mode": first["mode"],
        "segments": first["config"]["segments"],
        "segment_width": first["config"]["segment_width"],
        "architecture": first["config"].get("architecture", "single"),
        "hidden_dim": first["config"].get("hidden_dim"),
        "stage0_segment_width": first["config"].get("stage0_segment_width"),
        "parameter_count": first["config"]["parameter_count"],
        "model_scale": first["config"]["model_scale"],
        "coordinate_map": first["config"].get("coordinate_map", "raw"),
        "model_input_dim": first["config"].get(
            "model_input_dim", first["config"]["input_dim"]
        ),
        "output_dim": first["config"].get("output_dim", 1),
        "train_points": first["config"]["train_points"],
        "validation_points": first["config"]["validation_points"],
        "test_points": first["config"]["test_points"],
        "boundary_points": first["config"]["boundary_points"],
        "lm_epochs": first["config"]["lm_epochs"],
        "checkpoint_every": first["config"]["checkpoint_every"],
        "initialization": first["config"]["initialization"],
        "warm_started": first["config"].get("warm_start") is not None,
        "warm_start_source_mode": (
            first["config"].get("warm_start") or {}
        ).get("source_mode"),
        "selection_metric": first["config"]["selection_metric"],
        "partition": first["config"].get("partition"),
        "target_l2re": first["comparison"]["target_l2re"],
        "target_source": first["comparison"]["target_source"],
    }
    for record in records:
        candidate = {
            "case_name": record["case_name"],
            "experiment": record["experiment"],
            "not_an_independent_oracle": record.get(
                "not_an_independent_oracle", False
            ),
            "mode": record["mode"],
            "segments": record["config"]["segments"],
            "segment_width": record["config"]["segment_width"],
            "architecture": record["config"].get("architecture", "single"),
            "hidden_dim": record["config"].get("hidden_dim"),
            "stage0_segment_width": record["config"].get(
                "stage0_segment_width"
            ),
            "parameter_count": record["config"]["parameter_count"],
            "model_scale": record["config"]["model_scale"],
            "coordinate_map": record["config"].get("coordinate_map", "raw"),
            "model_input_dim": record["config"].get(
                "model_input_dim", record["config"]["input_dim"]
            ),
            "output_dim": record["config"].get("output_dim", 1),
            "train_points": record["config"]["train_points"],
            "validation_points": record["config"]["validation_points"],
            "test_points": record["config"]["test_points"],
            "boundary_points": record["config"]["boundary_points"],
            "lm_epochs": record["config"]["lm_epochs"],
            "checkpoint_every": record["config"]["checkpoint_every"],
            "initialization": record["config"]["initialization"],
            "warm_started": record["config"].get("warm_start") is not None,
            "warm_start_source_mode": (
                record["config"].get("warm_start") or {}
            ).get("source_mode"),
            "selection_metric": record["config"]["selection_metric"],
            "partition": record["config"].get("partition"),
            "target_l2re": record["comparison"]["target_l2re"],
            "target_source": record["comparison"]["target_source"],
        }
        if candidate != signature:
            raise ValueError(
                "inputs are not a like-for-like seed group: "
                f"expected {signature}, found {candidate}"
            )
        if record.get("not_a_pinn_result") is not True:
            raise ValueError("all inputs must be explicitly labelled not_a_pinn_result")

    metric_summaries = {}
    for group, metric in METRICS:
        if all(group in record["selected"]["test"] for record in records):
            values = [
                float(record["selected"]["test"][group][metric])
                for record in records
            ]
            metric_summaries[f"{group}_{metric}"] = _summary(values)
    if all("value_channels" in record["selected"]["test"] for record in records):
        for channel in first["selected"]["test"]["value_channels"]:
            metric_summaries[f"value_{channel}_l2re"] = _summary(
                [
                    float(
                        record["selected"]["test"]["value_channels"][channel][
                            "l2re"
                        ]
                    )
                    for record in records
                ]
            )
    if all(
        "channels" in record["selected"]["test"].get("value", {})
        for record in records
    ):
        for channel in first["selected"]["test"]["value"]["channels"]:
            metric_summaries[f"value_channel_{channel}_l2re"] = _summary(
                [
                    float(
                        record["selected"]["test"]["value"]["channels"][channel][
                            "l2re"
                        ]
                    )
                    for record in records
                ]
            )
    for metric in (
        "oracle_normalized_rms",
        "error_from_oracle_residual_normalized_rms",
    ):
        if all(
            "pde" in record["selected"]["test"]
            and metric in record["selected"]["test"]["pde"]
            for record in records
        ):
            metric_summaries[f"pde_{metric}"] = _summary(
                [
                    float(record["selected"]["test"]["pde"][metric])
                    for record in records
                ]
            )
    value_mean = float(metric_summaries["value_l2re"]["mean"])
    target = float(signature["target_l2re"])
    official_reference = None
    revealed = [record.get("official_reference_after_reveal") for record in records]
    if any(item is not None for item in revealed):
        if not all(item is not None for item in revealed):
            raise ValueError("official reference must be revealed in every run or no runs")
        if not all(
            record.get("official_reference_loaded_during_training_or_selection") is False
            for record in records
        ):
            raise ValueError("official reference leaked into training or model selection")
        point_counts = {int(item["point_count"]) for item in revealed}
        if len(point_counts) != 1:
            raise ValueError(f"official reference point counts differ: {point_counts}")
        official_reference = {
            "loaded_after_frozen_test": True,
            "point_count": point_counts.pop(),
            "model_vs_official_l2re": _summary(
                [float(item["model_vs_official"]["l2re"]) for item in revealed]
            ),
            "model_vs_exact_on_official_nodes_l2re": _summary(
                [
                    float(item["model_vs_exact_on_official_nodes"]["l2re"])
                    for item in revealed
                ]
            ),
            "exact_oracle_vs_official_l2re": _summary(
                [float(item["exact_oracle_vs_official"]["l2re"]) for item in revealed]
            ),
            "pass_count": sum(
                float(item["model_vs_official"]["l2re"]) < target
                for item in revealed
            ),
        }
    payload = {
        **signature,
        "experiment": f"{signature['experiment']} seed aggregate",
        "not_a_pinn_result": True,
        "seed_count": len(records),
        "seeds": sorted(int(record["config"]["seed"]) for record in records),
        "pass_count": sum(bool(record["passed_value_target"]) for record in records),
        "all_pass": all(bool(record["passed_value_target"]) for record in records),
        "r_cap_from_mean": value_mean / target,
        "metrics": metric_summaries,
        "official_reference_after_reveal": official_reference,
        "input_hashes": input_hashes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[oracle reachability aggregate] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
