# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata

import json
import subprocess
import sys
from pathlib import Path


def _reachability_record(seed: int) -> dict:
    return {
        "case_name": "Synthetic",
        "experiment": "test reachability",
        "not_a_pinn_result": True,
        "mode": "value",
        "config": {
            "seed": seed,
            "segments": 2,
            "segment_width": 1,
            "parameter_count": 8,
            "model_scale": 0.1,
            "input_dim": 1,
            "train_points": 8,
            "validation_points": 8,
            "test_points": 8,
            "boundary_points": 0,
            "lm_epochs": 1,
            "checkpoint_every": 1,
            "initialization": "test",
            "selection_metric": "validation value l2re",
        },
        "comparison": {
            "target_l2re": 1.0,
            "target_source": "test",
        },
        "selected": {"test": {"value": {"l2re": 0.1}}},
        "passed_value_target": True,
    }


def test_curated_pinnacle_release_results_are_valid():
    source_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            source_root / "scripts" / "validate_pinnacle_release_results.py",
            "--root",
            source_root,
        ],
        cwd=source_root,
        capture_output=True,
        check=True,
        text=True,
    )

    assert "22 supervised PINNacle result aggregates covering 20 cases" in (result.stdout)


def test_reachability_aggregate_uses_portable_input_names(tmp_path):
    source_root = Path(__file__).resolve().parents[2]
    input_paths = []
    for seed in (7, 42):
        input_path = tmp_path / f"run-{seed}" / f"seed-{seed}.json"
        input_path.parent.mkdir()
        input_path.write_text(json.dumps(_reachability_record(seed)), encoding="utf-8")
        input_paths.append(input_path)
    output_path = tmp_path / "aggregate.json"

    subprocess.run(
        [
            sys.executable,
            source_root / "examples" / "PINNacle" / "summarize_oracle_reachability.py",
            *input_paths,
            "--output",
            output_path,
        ],
        cwd=source_root,
        capture_output=True,
        check=True,
        text=True,
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert set(payload["input_hashes"]) == {"seed-7.json", "seed-42.json"}
    assert str(tmp_path) not in output_path.read_text(encoding="utf-8")
