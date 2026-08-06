#!/usr/bin/env python3
"""Regenerate the self-contained NestyNet Paper I accuracy artifacts.

All NestyNet rows must use the single 120-model native Paper I derivative-suite
run. No Paper III models or equation-specific reference overrides are accepted.

The workflow is resumable. Existing Adam and L-BFGS baseline checkpoints are
reused only when their recorded data split matches the declared run; otherwise
``--force-baselines`` is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paper1_release_manifest import (  # noqa: E402
    validate_release_manifest as validate_dual_identity_release_manifest,
)
from scripts.paper1_source_identity import validate_training_source_identity  # noqa: E402

WORKSPACE_ROOT = PROJECT_ROOT.parent
DERIVATIVES_DIR = PROJECT_ROOT / "examples" / "derivatives"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CHECKPOINT_ROOT = DERIVATIVES_DIR / "results"
DEFAULT_OUTPUT_DIR = DERIVATIVES_DIR / "results"
EXPECTED_EQUATIONS = 120
DATA_DOI = "10.5281/zenodo.21390410"
DATA_ARCHIVE_SHA256 = "8c692d6db840df3ba2c3276cfc445dcfd33d6581ac00b926369533df4d1cd3a2"
POLICY = "paper1_self_contained_nestynet_suite"
MANIFEST_SCHEMA_VERSION = 3
NESTYNET_SUITE_SUMMARY = "aifeyn_suite_summary.json"

METRIC_FILES = (
    "adam_vs_nestynet_paper_metrics.csv",
    "adam_vs_nestynet_operator_metrics.csv",
    "derivative_gap_metrics.csv",
)
PLOT_FILES = (
    "adam_vs_nestynet_scatter_2x2.pdf",
    "adam_vs_nestynet_operator_scatter_2x2.pdf",
    "derivative_gap_collapse.pdf",
    "derivative_gap_collapse.png",
)
SUMMARY_FILE = "paper1_accuracy_summary.json"

DECLARED_SUITE_CONFIGURATION = {
    "threads_per_fit": 1,
    "epochs": 10000,
    "epochs_min": 1000,
    "epochs_awful_check": 300,
    "awful_threshold": 10.0,
    "val_patience": 1000,
    "ndata_train": 15000,
    "ndata_val": 5000,
    "batch_size": 5000,
    "num_segments": 20,
    "model_scale": 0.1,
    "seed": 1234,
    "split_policy": "contiguous",
    "canonical_init": True,
    "evidence": False,
    "evidence_decay_start": 800,
    "evidence_decay_end": 900,
    "loss_target_stop": False,
    "device": "auto",
    "lm_strategy": "direct_solve",
    "chisq_tol": 1e-14,
    "fit_link_mode": "auto",
    "dynamic_range_threshold": 4.0,
    "asinh_loss_concentration_fraction": 0.01,
    "asinh_loss_concentration_threshold": 0.50,
    "asinh_probe_epochs": 300,
}

SUITE_CONFIGURATION_CHECKPOINT_KEYS = {
    "epochs": "epochs_requested",
    "epochs_min": "epochs_min",
    "epochs_awful_check": "epochs_awful_check",
    "awful_threshold": "awful_threshold",
    "asinh_loss_concentration_fraction": "asinh_loss_concentration_fraction",
    "asinh_loss_concentration_threshold": "asinh_loss_concentration_threshold",
    "asinh_probe_epochs": "asinh_probe_epochs",
    "batch_size": "batch_size",
    "canonical_init": "canonical_init",
    "chisq_tol": "chisq_tol",
    "evidence": "evidence",
    "evidence_decay_start": "evidence_decay_start",
    "evidence_decay_end": "evidence_decay_end",
    "fit_link_mode": "fit_link_mode",
    "lm_strategy": "lm_strategy",
    "loss_target_stop": "loss_target_stop",
    "model_scale": "model_scale",
    "ndata_train": "ndata_train",
    "ndata_val": "ndata_val",
    "num_segments": "num_segments",
    "seed": "seed",
    "split_policy": "split_policy",
    "val_patience": "val_patience",
}

SUMMARY_RESULT_CHECKPOINT_KEYS = {
    "best_epoch": "best_epoch",
    "best_train_loss": "best_train_loss",
    "best_val_loss": "best_val_loss",
    "fit_y_link": "fit_y_link",
    "fit_y_link_scale": "fit_y_link_scale",
    "loss_target_stop": "loss_target_stop",
    "ndata_train": "ndata_train",
    "ndata_val": "ndata_val",
    "num_segments": "num_segments",
    "training_source_identity": "training_source_identity",
    "val_patience": "val_patience",
}


def default_nestynet_dir() -> Path:
    bundled = PROJECT_ROOT / "paper1_artifacts" / "nestynet_models"
    if bundled.is_dir():
        return bundled
    return DERIVATIVES_DIR / "results" / "nestynet_models"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def combined_digest(paths: Iterable[Path]) -> str:
    """Hash sorted filenames and file hashes, independent of parent directory."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_command(
    command: list[str],
    *,
    dry_run: bool,
    log_path: Path | None = None,
) -> None:
    print(f"+ {shlex.join(command)}", flush=True)
    if dry_run:
        return
    if log_path is None:
        subprocess.run(command, check=True)
        return

    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(completed.stdout, end="")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(completed.stdout, encoding="utf-8")


def base_from_data_stem(data_stem: str) -> str:
    suffix = "_data"
    return data_stem[: -len(suffix)] if data_stem.endswith(suffix) else data_stem


def problem_id(name: str) -> int:
    if not name.startswith("pb") or len(name) < 5 or not name[2:5].isdigit():
        raise ValueError(f"invalid AI Feynman problem name: {name!r}")
    return int(name[2:5])


def _portable_data_path(data_stem: str) -> str:
    return f"data/{data_stem}.csv"


def _portable_model_path(filename: str) -> str:
    return f"nestynet_models/{filename}"


def canonicalize_nestynet_paths(nestynet_dir: Path, model_paths: list[Path]) -> None:
    """Remove machine-local paths without changing any fitted tensors."""
    changed = 0
    for path in model_paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"NestyNet checkpoint is not a mapping: {path}")
        expected = _portable_data_path(path.stem)
        if checkpoint.get("data_path") == expected:
            continue
        checkpoint["data_path"] = expected
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            torch.save(checkpoint, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        changed += 1

    summary_path = nestynet_dir / NESTYNET_SUITE_SUMMARY
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_changed = False
    for result in summary.get("results", []):
        equation = str(result.get("equation", ""))
        data_stem = f"{equation}_data"
        model_name = f"{data_stem}.pth"
        portable_data = _portable_data_path(data_stem)
        portable_model = _portable_model_path(model_name)
        if result.get("data_path") != portable_data:
            result["data_path"] = portable_data
            summary_changed = True
        if result.get("checkpoint_path") != portable_model:
            result["checkpoint_path"] = portable_model
            summary_changed = True
    if summary_changed:
        temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, summary_path)

    for path in [*model_paths, summary_path]:
        content = path.read_bytes()
        if (b"/" + b"Users/") in content or (b"/Data" + b"Dir/") in content:
            raise RuntimeError(f"machine-local path remains in {path}")
    print(f"Canonicalized path metadata in {changed} NestyNet checkpoint(s).")


def validate_nestynet_models(
    nestynet_dir: Path,
    data_dir: Path,
    *,
    training_source_root: Path,
    expected_equations: int,
    limit: int | None,
    fetch_data: bool,
    dry_run: bool,
    require_portable_paths: bool = True,
) -> dict[str, Any]:
    if not nestynet_dir.is_dir():
        raise FileNotFoundError(
            f"Paper I NestyNet model directory not found: {nestynet_dir}\n"
            "Run the Paper I derivative suite or pass --nestynet-dir."
        )

    model_paths = sorted(nestynet_dir.glob("*.pth"))
    if len(model_paths) != expected_equations:
        raise RuntimeError(
            f"expected {expected_equations} Paper I NestyNet .pth files in "
            f"{nestynet_dir}, found {len(model_paths)}"
        )
    ids = [problem_id(path.name) for path in model_paths]
    expected_ids = set(range(expected_equations))
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        raise RuntimeError(
            "Paper I NestyNet model IDs are incomplete or duplicated: "
            f"missing={sorted(expected_ids - set(ids))[:5]}, "
            f"extra={sorted(set(ids) - expected_ids)[:5]}"
        )

    summary_path = nestynet_dir / NESTYNET_SUITE_SUMMARY
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing Paper I NestyNet suite summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("total_equations") != expected_equations
        or summary.get("successful") != expected_equations
        or summary.get("failed") != 0
        or summary.get("format_version") != 2
    ):
        raise RuntimeError(f"NestyNet suite summary is not a {expected_equations}/"
                           f"{expected_equations} successful run: {summary_path}")
    training_source_identity = validate_training_source_identity(
        summary.get("training_source_identity"),
        project_root=training_source_root,
        context=f"Paper I suite training-source identity in {summary_path}",
    )
    if summary.get("training_source_identity_verified_at_completion") is not True:
        raise RuntimeError(
            f"Paper I source was not stable through suite completion: {summary_path}"
        )
    summary_results = summary.get("results")
    if not isinstance(summary_results, list) or len(summary_results) != expected_equations:
        raise RuntimeError(f"NestyNet suite summary has an invalid result list: {summary_path}")
    summary_by_id: dict[int, dict[str, Any]] = {}
    for result in summary_results:
        if not isinstance(result, dict):
            raise RuntimeError(f"non-mapping result in {summary_path}")
        result_id = problem_id(str(result.get("equation", "")))
        if result_id in summary_by_id:
            raise RuntimeError(f"duplicate problem ID pb{result_id:03d} in {summary_path}")
        if not result.get("success"):
            raise RuntimeError(f"unsuccessful problem ID pb{result_id:03d} in {summary_path}")
        summary_by_id[result_id] = result
    if set(summary_by_id) != expected_ids:
        raise RuntimeError(f"NestyNet suite summary problem IDs are incomplete: {summary_path}")
    skipped = summary.get("skipped")
    skipped_results = sum(result.get("skipped") is True for result in summary_results)
    if (
        isinstance(skipped, bool)
        or not isinstance(skipped, int)
        or skipped != skipped_results
    ):
        raise RuntimeError(f"NestyNet suite summary has an inconsistent skip count: {summary_path}")

    missing_data: list[Path] = []
    missing_metadata: list[Path] = []
    for model_path in model_paths:
        data_stem = model_path.stem
        base = base_from_data_stem(data_stem)
        data_path = data_dir / f"{data_stem}.csv"
        metadata_path = data_dir / f"{base}_metadata.txt"
        if not data_path.is_file():
            missing_data.append(data_path)
        if not metadata_path.is_file():
            missing_metadata.append(metadata_path)

    if missing_metadata:
        preview = "\n".join(f"  {path}" for path in missing_metadata[:5])
        raise RuntimeError(
            f"missing {len(missing_metadata)} equation metadata file(s):\n{preview}"
        )

    if missing_data and fetch_data:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "data" / "fetch_aif_data.py"),
            "--output-dir",
            str(data_dir),
        ]
        if len(missing_data) != len(model_paths):
            command.append("--force")
        run_command(command, dry_run=dry_run)
        if not dry_run:
            missing_data = [path for path in missing_data if not path.is_file()]

    if missing_data and not (fetch_data and dry_run):
        preview = "\n".join(f"  {path}" for path in missing_data[:5])
        raise RuntimeError(
            f"missing {len(missing_data)} exact AI Feynman CSV(s):\n{preview}\n"
            "Run `python data/fetch_aif_data.py`, or add --fetch-data."
        )

    selected_models = model_paths[:limit] if limit is not None else model_paths
    equations: list[str] = []
    asinh_equations: list[str] = []
    unsupported_links: list[tuple[str, object]] = []
    required_keys = {
        "model1_state_dict",
        "model2_state_dict",
        "data_stem",
        "seed",
        "split_policy",
        "ndata_train",
        "ndata_val",
        "num_segments",
        "fit_y_link",
        "fit_y_link_scale",
        "training_source_identity",
    }
    suite_configuration = summary.get("configuration")
    expected_configuration_keys = {*DECLARED_SUITE_CONFIGURATION, "jobs"}
    if not isinstance(suite_configuration, dict):
        raise RuntimeError(f"NestyNet suite summary has no configuration: {summary_path}")
    if set(suite_configuration) != expected_configuration_keys:
        raise RuntimeError(
            f"NestyNet suite summary has an incomplete or unexpected configuration: "
            f"{summary_path}"
        )
    mismatched_configuration = {
        key: (suite_configuration.get(key), expected)
        for key, expected in DECLARED_SUITE_CONFIGURATION.items()
        if suite_configuration.get(key) != expected
    }
    jobs = suite_configuration.get("jobs")
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        mismatched_configuration["jobs"] = (jobs, "positive integer")
    if mismatched_configuration:
        raise RuntimeError(
            "NestyNet suite summary does not match the declared Paper I configuration: "
            f"{mismatched_configuration}"
        )
    for model_path in selected_models:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"NestyNet checkpoint is not a mapping: {model_path}")
        if checkpoint.get("format_version") != 3:
            raise RuntimeError(f"unsupported NestyNet checkpoint format in {model_path}")
        missing_keys = sorted(required_keys - set(checkpoint))
        if missing_keys:
            raise RuntimeError(f"{model_path.name} lacks checkpoint keys: {missing_keys}")
        if checkpoint.get("source") != "examples.derivatives.fit_aifeyn":
            raise RuntimeError(f"unexpected NestyNet checkpoint source in {model_path}")
        if checkpoint.get("data_stem") != model_path.stem:
            raise RuntimeError(f"data stem mismatch in {model_path}")
        expected_equation = base_from_data_stem(model_path.stem)
        expected_data_path = _portable_data_path(model_path.stem)
        checkpoint_data_path = str(checkpoint.get("data_path", ""))
        if Path(checkpoint_data_path).name != f"{model_path.stem}.csv":
            raise RuntimeError(f"checkpoint data-path mismatch in {model_path}")
        if require_portable_paths and checkpoint_data_path != expected_data_path:
            raise RuntimeError(f"checkpoint data path is not portable in {model_path}")
        item_id = problem_id(model_path.name)
        summary_item = summary_by_id[item_id]
        if summary_item.get("equation") != expected_equation:
            raise RuntimeError(f"suite summary equation mismatch for {model_path.name}")
        summary_data_path = str(summary_item.get("data_path", ""))
        if Path(summary_data_path).name != f"{model_path.stem}.csv":
            raise RuntimeError(f"suite summary data mismatch for {model_path.name}")
        summary_checkpoint_path = str(summary_item.get("checkpoint_path", ""))
        if Path(summary_checkpoint_path).name != model_path.name:
            raise RuntimeError(f"suite summary checkpoint mismatch for {model_path.name}")
        if require_portable_paths and (
            summary_data_path != expected_data_path
            or summary_checkpoint_path != _portable_model_path(model_path.name)
        ):
            raise RuntimeError(f"suite summary paths are not portable for {model_path.name}")
        if not isinstance(summary_item.get("skipped"), bool) or summary_item.get("error") is not None:
            raise RuntimeError(f"suite summary status mismatch for {model_path.name}")
        for summary_key, checkpoint_key in SUMMARY_RESULT_CHECKPOINT_KEYS.items():
            if summary_item.get(summary_key) != checkpoint.get(checkpoint_key):
                raise RuntimeError(
                    f"suite summary/checkpoint mismatch for {model_path.name}: {summary_key}"
                )
        for summary_key, checkpoint_key in SUITE_CONFIGURATION_CHECKPOINT_KEYS.items():
            if checkpoint.get(checkpoint_key) != suite_configuration[summary_key]:
                raise RuntimeError(
                    f"suite/checkpoint configuration mismatch for {model_path.name}: "
                    f"{summary_key}"
                )
        fit_link = checkpoint.get("fit_y_link")
        if fit_link in (None, "none", "identity"):
            pass
        elif fit_link == "asinh":
            asinh_equations.append(base_from_data_stem(model_path.stem))
        else:
            unsupported_links.append((model_path.name, fit_link))
        equations.append(base_from_data_stem(model_path.stem))

    if unsupported_links:
        raise RuntimeError(f"unsupported Paper I fit_y_link values: {unsupported_links}")

    print(
        f"Validated {len(model_paths)} self-contained Paper I NestyNet models; "
        f"selected {len(equations)} equation(s), {len(asinh_equations)} with fit_y_link=asinh."
    )
    if fetch_data and dry_run and missing_data:
        print("Data validation is deferred until the displayed fetch command runs.")

    return {
        "all_model_paths": model_paths,
        "selected_model_paths": selected_models,
        "equations": equations,
        "asinh_equations": asinh_equations,
        "model_combined_sha256": combined_digest(model_paths),
        "suite_summary_path": summary_path,
        "suite_summary_sha256": sha256_file(summary_path),
        "suite_configuration": suite_configuration,
        "training_source_identity": training_source_identity,
    }


def checkpoint_layout(root: Path) -> dict[str, Path]:
    return {
        "adam": root / "mlp_models",
        "lbfgs": root / "mlp_models_lbfgs",
        "asinh_adam": root / "mlp_models_asinh",
        "asinh_lbfgs": root / "mlp_models_lbfgs_asinh",
    }


def train_nestynet_suite(
    data_dir: Path,
    nestynet_dir: Path,
    *,
    jobs: int,
    force: bool,
    dry_run: bool,
) -> None:
    """Run the declared native Paper I NestyNet training protocol."""
    command = [
        sys.executable,
        str(DERIVATIVES_DIR / "run_aifeyn_suite.py"),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(nestynet_dir),
        "--jobs",
        str(jobs),
        "--threads-per-fit",
        "1",
        "--start-id",
        "0",
        "--end-id",
        "119",
        "--epochs",
        "10000",
        "--epochs-min",
        "1000",
        "--epochs-awful-check",
        "300",
        "--awful-threshold",
        "10.0",
        "--ndata-train",
        str(DECLARED_SUITE_CONFIGURATION["ndata_train"]),
        "--ndata-val",
        str(DECLARED_SUITE_CONFIGURATION["ndata_val"]),
        "--batch-size",
        "5000",
        "--num-segments",
        str(DECLARED_SUITE_CONFIGURATION["num_segments"]),
        "--model-scale",
        "0.1",
        "--seed",
        "1234",
        "--split-policy",
        "contiguous",
        "--lm-strategy",
        "direct_solve",
        "--chisq-tol",
        "1e-14",
        "--val-patience",
        "1000",
        "--canonical-init",
        "--no-evidence",
        "--no-loss-target-stop",
        "--fit-link",
        "auto",
        "--dynamic-range-threshold",
        "4.0",
        "--asinh-loss-concentration-fraction",
        str(DECLARED_SUITE_CONFIGURATION["asinh_loss_concentration_fraction"]),
        "--asinh-loss-concentration-threshold",
        str(DECLARED_SUITE_CONFIGURATION["asinh_loss_concentration_threshold"]),
        "--asinh-probe-epochs",
        str(DECLARED_SUITE_CONFIGURATION["asinh_probe_epochs"]),
        "--summary",
        str(nestynet_dir / NESTYNET_SUITE_SUMMARY),
    ]
    if force:
        command.append("--force")
    run_command(command, dry_run=dry_run)


def prepare_nestynet_training_data(
    data_dir: Path,
    *,
    expected_equations: int,
    fetch_data: bool,
    dry_run: bool,
) -> None:
    """Ensure the declared problem IDs have data and metadata before training."""
    expected_ids = set(range(int(expected_equations)))
    data_ids = {problem_id(path.name) for path in data_dir.glob("pb*_data.csv")}
    metadata_ids = {problem_id(path.name) for path in data_dir.glob("pb*_metadata.txt")}
    missing_data = sorted(expected_ids - data_ids)
    missing_metadata = sorted(expected_ids - metadata_ids)
    if not missing_data and not missing_metadata:
        return
    if not fetch_data:
        raise FileNotFoundError(
            "Paper I training data are incomplete: "
            f"missing data IDs={missing_data[:5]}, metadata IDs={missing_metadata[:5]}. "
            "Run `python data/fetch_aif_data.py`, or add --fetch-data."
        )

    command = [
        sys.executable,
        str(PROJECT_ROOT / "data" / "fetch_aif_data.py"),
        "--output-dir",
        str(data_dir),
    ]
    if data_ids or metadata_ids:
        command.append("--force")
    run_command(command, dry_run=dry_run)
    if dry_run:
        return

    data_ids = {problem_id(path.name) for path in data_dir.glob("pb*_data.csv")}
    metadata_ids = {problem_id(path.name) for path in data_dir.glob("pb*_metadata.txt")}
    missing_data = sorted(expected_ids - data_ids)
    missing_metadata = sorted(expected_ids - metadata_ids)
    if missing_data or missing_metadata:
        raise RuntimeError(
            "Verified data fetch did not install the declared suite: "
            f"missing data IDs={missing_data[:5]}, metadata IDs={missing_metadata[:5]}"
        )


def train_baselines(
    data_dir: Path,
    checkpoint_root: Path,
    equations: list[str],
    asinh_equations: list[str],
    *,
    jobs: int,
    force: bool,
    dry_run: bool,
) -> None:
    layout = checkpoint_layout(checkpoint_root)
    only = ",".join(equations)
    common_adam = [
        sys.executable,
        str(DERIVATIVES_DIR / "run_mlp_suite.py"),
        "--data_dir",
        str(data_dir),
        "--jobs",
        str(jobs),
        "--ndata_train",
        str(DECLARED_SUITE_CONFIGURATION["ndata_train"]),
        "--ndata_val",
        str(DECLARED_SUITE_CONFIGURATION["ndata_val"]),
        "--only",
        only,
    ]
    command = [
        *common_adam,
        "--output_dir",
        str(layout["adam"]),
        "--target_transform",
        "identity",
        "--summary",
        str(layout["adam"] / "mlp_suite_summary.json"),
    ]
    if force:
        command.append("--force")
    run_command(command, dry_run=dry_run)

    common_lbfgs = [
        sys.executable,
        str(DERIVATIVES_DIR / "train_mlp_lbfgs.py"),
        "--data_dir",
        str(data_dir),
        "--jobs",
        str(jobs),
        "--ndata_train",
        str(DECLARED_SUITE_CONFIGURATION["ndata_train"]),
        "--ndata_val",
        str(DECLARED_SUITE_CONFIGURATION["ndata_val"]),
        "--only",
        only,
    ]
    command = [
        *common_lbfgs,
        "--adam_dir",
        str(layout["adam"]),
        "--output_dir",
        str(layout["lbfgs"]),
        "--summary",
        str(layout["lbfgs"] / "mlp_lbfgs_summary.json"),
    ]
    if force:
        command.append("--force")
    run_command(command, dry_run=dry_run)

    if not asinh_equations:
        print("No centered-asinh NestyNet fits selected; skipping transformed baselines.")
        return

    asinh_only = ",".join(asinh_equations)
    command = [
        sys.executable,
        str(DERIVATIVES_DIR / "run_mlp_suite.py"),
        "--data_dir",
        str(data_dir),
        "--jobs",
        str(jobs),
        "--ndata_train",
        str(DECLARED_SUITE_CONFIGURATION["ndata_train"]),
        "--ndata_val",
        str(DECLARED_SUITE_CONFIGURATION["ndata_val"]),
        "--only",
        asinh_only,
        "--output_dir",
        str(layout["asinh_adam"]),
        "--target_transform",
        "centered_asinh",
        "--summary",
        str(layout["asinh_adam"] / "mlp_suite_summary.json"),
    ]
    if force:
        command.append("--force")
    run_command(command, dry_run=dry_run)

    command = [
        sys.executable,
        str(DERIVATIVES_DIR / "train_mlp_lbfgs.py"),
        "--data_dir",
        str(data_dir),
        "--jobs",
        str(jobs),
        "--ndata_train",
        str(DECLARED_SUITE_CONFIGURATION["ndata_train"]),
        "--ndata_val",
        str(DECLARED_SUITE_CONFIGURATION["ndata_val"]),
        "--only",
        asinh_only,
        "--adam_dir",
        str(layout["asinh_adam"]),
        "--output_dir",
        str(layout["asinh_lbfgs"]),
        "--summary",
        str(layout["asinh_lbfgs"] / "mlp_lbfgs_summary.json"),
    ]
    if force:
        command.append("--force")
    run_command(command, dry_run=dry_run)


def metric_commands(
    data_dir: Path,
    nestynet_dir: Path,
    checkpoint_root: Path,
    output_dir: Path,
    *,
    max_equations: int | None,
    main_max_samples: int,
    operator_max_samples: int,
    gap_max_samples: int,
) -> list[list[str]]:
    layout = checkpoint_layout(checkpoint_root)
    common = [
        "--data_dir",
        str(data_dir),
        "--adam_dir",
        str(layout["adam"]),
        "--lbfgs_dir",
        str(layout["lbfgs"]),
        "--asinh_adam_dir",
        str(layout["asinh_adam"]),
        "--asinh_lbfgs_dir",
        str(layout["asinh_lbfgs"]),
        "--reference_dir",
        str(nestynet_dir),
        # nargs='*' with no values explicitly disables every legacy override.
        "--reference_override_dir",
        "--ref_train_points",
        str(DECLARED_SUITE_CONFIGURATION["ndata_train"]),
        "--ref_val_points",
        str(DECLARED_SUITE_CONFIGURATION["ndata_val"]),
    ]
    specifications = (
        (
            "build_adam_nestynet_paper_metrics.py",
            "adam_vs_nestynet_paper_metrics.csv",
            main_max_samples,
        ),
        (
            "build_adam_nestynet_operator_metrics.py",
            "adam_vs_nestynet_operator_metrics.csv",
            operator_max_samples,
        ),
        (
            "build_derivative_gap_metrics.py",
            "derivative_gap_metrics.csv",
            gap_max_samples,
        ),
    )
    commands: list[list[str]] = []
    for script, filename, max_samples in specifications:
        command = [
            sys.executable,
            str(DERIVATIVES_DIR / script),
            *common,
            "--output_csv",
            str(output_dir / filename),
            "--max_samples",
            str(max_samples),
        ]
        if max_equations is not None:
            command.extend(("--max_equations", str(max_equations)))
        commands.append(command)
    return commands


def canonicalize_metric_paths(path: Path) -> None:
    """Replace machine-local checkpoint paths with stable artifact labels."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise RuntimeError(f"metric table has no header: {path}")
        rows = list(reader)

    for row in rows:
        checkpoint = row.get("checkpoint_path", "")
        if not checkpoint:
            continue
        filename = Path(checkpoint).name
        if row.get("model_type") == "nestynet":
            row["checkpoint_path"] = f"nestynet_models/{filename}"
        else:
            parent = Path(checkpoint).parent.name
            row["checkpoint_path"] = f"baseline_checkpoints/{parent}/{filename}"

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_bool(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"invalid boolean value {value!r}")


def validate_metric_table(path: Path, expected_equations: set[str]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing Paper I metric table: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"empty Paper I metric table: {path}")

    actual_equations = {row.get("equation", "") for row in rows}
    if actual_equations != expected_equations:
        missing = sorted(expected_equations - actual_equations)
        extra = sorted(actual_equations - expected_equations)
        raise RuntimeError(
            f"{path.name} equation set mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )

    model_types: dict[str, set[str]] = {equation: set() for equation in expected_equations}
    rejected: set[str] = set()
    reference_sources: set[str] = set()
    for row in rows:
        equation = row["equation"]
        model_types[equation].add(row.get("model_type", ""))
        if "ref_comparison_accept" in row and not parse_bool(row["ref_comparison_accept"]):
            rejected.add(equation)
        source = row.get("reference_mod_source")
        if source:
            reference_sources.add(source)
        if "reference_override" in " ".join(row.values()):
            raise RuntimeError(f"legacy reference override found in {path.name}: {equation}")
        if row.get("model_type") == "nestynet":
            expected_path = f"nestynet_models/{row['data_stem']}.pth"
            if row.get("checkpoint_path") != expected_path:
                raise RuntimeError(
                    f"noncanonical Paper I NestyNet checkpoint in {path.name}: "
                    f"{row.get('checkpoint_path')!r}"
                )

    incomplete = {
        equation: sorted({"adam", "adam_lbfgs", "nestynet"} - types)
        for equation, types in model_types.items()
        if not {"adam", "adam_lbfgs", "nestynet"}.issubset(types)
    }
    if incomplete:
        raise RuntimeError(f"missing model families in {path.name}: {incomplete}")
    if rejected:
        raise RuntimeError(
            f"{path.name} has {len(rejected)} rejected Paper I NestyNet fit(s): "
            f"{', '.join(sorted(rejected))}. Inspect the declared suite; "
            "do not substitute equation-specific refits."
        )
    if reference_sources and reference_sources != {"reference_dir"}:
        raise RuntimeError(
            f"unexpected reference sources in {path.name}: {sorted(reference_sources)}"
        )

    return {
        "filename": path.name,
        "sha256": sha256_file(path),
        "rows": len(rows),
        "equations": len(actual_equations),
        "accepted_equations": len(actual_equations) - len(rejected),
        "reference_sources": sorted(reference_sources),
    }


def validate_metrics(output_dir: Path, equations: list[str]) -> dict[str, dict[str, Any]]:
    expected = set(equations)
    return {
        filename: validate_metric_table(output_dir / filename, expected)
        for filename in METRIC_FILES
    }


def write_accuracy_summary(output_dir: Path) -> dict[str, Any]:
    """Write the panel statistics needed to reconcile figures and manuscript text."""
    import numpy as np
    import pandas as pd

    def accepted_frame(path: Path) -> Any:
        frame = pd.read_csv(path)
        if "ref_comparison_accept" in frame.columns:
            accepted = frame["ref_comparison_accept"].map(
                lambda value: parse_bool(str(value))
            )
            frame = frame.loc[accepted].copy()
        return frame

    def panel_statistics(
        frame: Any,
        specifications: tuple[tuple[str, str, bool], ...],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for metric_kind, metric_column, aggregate in specifications:
            panel = frame.loc[frame["metric_kind"] == metric_kind]
            if aggregate:
                panel = (
                    panel.groupby(["equation", "model_type"], as_index=False)[metric_column]
                    .median()
                )
            else:
                panel = panel[["equation", "model_type", metric_column]].copy()
            nestynet = panel.loc[
                panel["model_type"] == "nestynet", ["equation", metric_column]
            ].rename(columns={metric_column: "nestynet_error"})
            baselines: dict[str, Any] = {}
            for model_type in ("adam", "adam_lbfgs"):
                baseline = panel.loc[
                    panel["model_type"] == model_type, ["equation", metric_column]
                ].rename(columns={metric_column: "baseline_error"})
                paired = baseline.merge(nestynet, on="equation", how="inner")
                finite = (
                    np.isfinite(paired["baseline_error"])
                    & np.isfinite(paired["nestynet_error"])
                    & (paired["baseline_error"] > 0)
                    & (paired["nestynet_error"] > 0)
                )
                paired = paired.loc[finite]
                ratio = paired["baseline_error"] / paired["nestynet_error"]
                if len(paired):
                    baselines[model_type] = {
                        "n": int(len(paired)),
                        "median_improvement": float(ratio.median()),
                        "nestynet_better_percent": float(
                            100.0
                            * (paired["nestynet_error"] < paired["baseline_error"]).mean()
                        ),
                    }
                else:
                    baselines[model_type] = {
                        "n": 0,
                        "median_improvement": None,
                        "nestynet_better_percent": None,
                    }
            result[metric_kind] = {
                "metric": metric_column,
                "aggregate_axes_by_median": aggregate,
                "baselines": baselines,
            }
        return result

    main_frame = accepted_frame(output_dir / METRIC_FILES[0])
    operator_frame = accepted_frame(output_dir / METRIC_FILES[1])
    gap_frame = accepted_frame(output_dir / METRIC_FILES[2])

    main = panel_statistics(
        main_frame,
        (
            ("function", "relative_l2", False),
            ("derivative1", "relative_l2", True),
            ("derivative2", "mae", True),
            ("integral", "relative_l2", True),
        ),
    )
    operators = panel_statistics(
        operator_frame,
        (
            ("directional_derivative", "relative_l2", False),
            ("mixed_partial", "mae", True),
            ("directional_curvature", "mae", False),
            ("laplacian", "mae", False),
        ),
    )

    gap_frame = gap_frame.copy()
    gap_frame["tightness_ratio"] = gap_frame["grad_err_rms"] / np.sqrt(
        gap_frame["value_err_rms"] * gap_frame["hess_err_rms"]
    )
    gap_families: dict[str, Any] = {}
    for model_type in ("adam", "adam_lbfgs", "nestynet"):
        family = gap_frame.loc[gap_frame["model_type"] == model_type]
        ratio = family["tightness_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
        gradient = family["grad_err_rms"].replace([np.inf, -np.inf], np.nan).dropna()
        gap_families[model_type] = {
            "n": int(len(ratio)),
            "tightness_ratio_p05": float(ratio.quantile(0.05)),
            "tightness_ratio_median": float(ratio.median()),
            "tightness_ratio_p95": float(ratio.quantile(0.95)),
            "within_factor_1_5_percent": float(
                100.0 * ((ratio >= (1.0 / 1.5)) & (ratio <= 1.5)).mean()
            ),
            "within_factor_2_percent": float(
                100.0 * ((ratio >= 0.5) & (ratio <= 2.0)).mean()
            ),
            "gradient_error_decades": float(
                np.log10(gradient.max() / gradient.min()) if len(gradient) else np.nan
            ),
        }

    nestynet_gap = gap_frame.loc[
        gap_frame["model_type"] == "nestynet",
        ["equation", "value_err_rms", "grad_err_rms", "hess_err_rms"],
    ]
    improvement: dict[str, Any] = {}
    for model_type in ("adam", "adam_lbfgs"):
        baseline_gap = gap_frame.loc[
            gap_frame["model_type"] == model_type,
            ["equation", "value_err_rms", "grad_err_rms", "hess_err_rms"],
        ]
        paired = baseline_gap.merge(
            nestynet_gap,
            on="equation",
            suffixes=("_baseline", "_nestynet"),
        )
        value_gain = paired["value_err_rms_baseline"] / paired["value_err_rms_nestynet"]
        gradient_gain = paired["grad_err_rms_baseline"] / paired["grad_err_rms_nestynet"]
        hessian_gain = paired["hess_err_rms_baseline"] / paired["hess_err_rms_nestynet"]
        predicted_gradient_gain = np.sqrt(value_gain * hessian_gain)
        prediction_ratio = gradient_gain / predicted_gradient_gain
        improvement[model_type] = {
            "n": int(len(paired)),
            "median_value_gain": float(value_gain.median()),
            "median_gradient_gain": float(gradient_gain.median()),
            "median_hessian_gain": float(hessian_gain.median()),
            "median_predicted_gradient_gain": float(predicted_gradient_gain.median()),
            "median_measured_over_predicted": float(prediction_ratio.median()),
            "median_absolute_prediction_offset_percent": float(
                100.0 * np.median(np.abs(prediction_ratio - 1.0))
            ),
        }

    summary = {
        "schema_version": 1,
        "policy": POLICY,
        "main_figure": main,
        "operator_figure": operators,
        "derivative_gap": {
            "families": gap_families,
            "baseline_to_nestynet_improvement": improvement,
        },
    }
    path = output_dir / SUMMARY_FILE
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote manuscript statistics: {path}")
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def generate_plots(output_dir: Path, *, dry_run: bool) -> None:
    specifications = (
        (
            "plot_adam_nestynet_scatter_2x2.py",
            [
                "--input_csv",
                str(output_dir / METRIC_FILES[0]),
                "--output_png",
                str(output_dir / PLOT_FILES[0]),
            ],
            "adam_vs_nestynet_scatter_2x2.log",
        ),
        (
            "plot_adam_nestynet_operator_scatter_2x2.py",
            [
                "--input_csv",
                str(output_dir / METRIC_FILES[1]),
                "--output_png",
                str(output_dir / PLOT_FILES[1]),
            ],
            "adam_vs_nestynet_operator_scatter_2x2.log",
        ),
        (
            "plot_derivative_gap_collapse.py",
            [
                "--input_csv",
                str(output_dir / METRIC_FILES[2]),
                "--output_pdf",
                str(output_dir / PLOT_FILES[2]),
                "--output_png",
                str(output_dir / PLOT_FILES[3]),
                "--filter_failed_reference_stagea",
            ],
            "derivative_gap_collapse.log",
        ),
    )
    for script, arguments, log_name in specifications:
        run_command(
            [sys.executable, str(DERIVATIVES_DIR / script), *arguments],
            dry_run=dry_run,
            log_path=output_dir / log_name,
        )


def baseline_manifest(checkpoint_root: Path, equations: list[str], asinh: list[str]) -> dict[str, Any]:
    layout = checkpoint_layout(checkpoint_root)
    specifications = {
        "adam": (layout["adam"], equations, "{equation}_adam.pt"),
        "lbfgs": (layout["lbfgs"], equations, "{equation}_adam_lbfgs.pt"),
        "asinh_adam": (layout["asinh_adam"], asinh, "{equation}_adam.pt"),
        "asinh_lbfgs": (layout["asinh_lbfgs"], asinh, "{equation}_adam_lbfgs.pt"),
    }
    result: dict[str, Any] = {}
    for family, (directory, selected, pattern) in specifications.items():
        paths = [directory / pattern.format(equation=equation) for equation in selected]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise RuntimeError(
                f"missing {len(missing)} {family} checkpoint(s): {', '.join(missing[:5])}"
            )
        result[family] = {
            "count": len(paths),
            "combined_sha256": combined_digest(paths),
        }
    return result


def build_manifest(
    output_dir: Path,
    checkpoint_root: Path,
    nestynet_info: dict[str, Any],
    metric_info: dict[str, dict[str, Any]],
    summary_info: dict[str, Any],
) -> dict[str, Any]:
    plots = {}
    for filename in PLOT_FILES:
        path = output_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing Paper I plot: {path}")
        plots[filename] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "policy": POLICY,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "training_source_identity": nestynet_info["training_source_identity"],
        "data": {
            "doi": DATA_DOI,
            "archive_sha256": DATA_ARCHIVE_SHA256,
            "noise_level": "0.000",
        },
        "nestynet_models": {
            "count": len(nestynet_info["all_model_paths"]),
            "combined_sha256": nestynet_info["model_combined_sha256"],
            "suite_summary": {
                "filename": NESTYNET_SUITE_SUMMARY,
                "sha256": nestynet_info["suite_summary_sha256"],
                "bytes": nestynet_info["suite_summary_path"].stat().st_size,
            },
            "training_configuration": nestynet_info["suite_configuration"],
            "selected_equations": nestynet_info["equations"],
            "asinh_equations": nestynet_info["asinh_equations"],
        },
        "baselines": baseline_manifest(
            checkpoint_root,
            nestynet_info["equations"],
            nestynet_info["asinh_equations"],
        ),
        "metrics": metric_info,
        "summary": summary_info,
        "plots": plots,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": package_version("torch"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "matplotlib": package_version("matplotlib"),
        },
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote provenance manifest: {path}")


def validate_manifest(
    output_dir: Path,
    nestynet_info: dict[str, Any],
    metric_info: dict[str, dict[str, Any]],
    *,
    checkpoint_root: Path | None = None,
) -> None:
    path = output_dir / "paper1_accuracy_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {path}; run this script with --stage finalize or --stage all"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise RuntimeError(
            f"unsupported Paper I manifest schema: {manifest.get('schema_version')!r}"
        )
    if manifest.get("policy") != POLICY:
        raise RuntimeError(f"unexpected reference policy in {path}: {manifest.get('policy')!r}")
    if (
        manifest.get("training_source_identity")
        != nestynet_info["training_source_identity"]
    ):
        raise RuntimeError(
            "manifest does not identify the Paper I executable training tree"
        )
    expected_data = {
        "doi": DATA_DOI,
        "archive_sha256": DATA_ARCHIVE_SHA256,
        "noise_level": "0.000",
    }
    if manifest.get("data") != expected_data:
        raise RuntimeError("manifest does not identify the exact Paper I Zenodo data")
    expected_models = {
        "count": len(nestynet_info["all_model_paths"]),
        "combined_sha256": nestynet_info["model_combined_sha256"],
        "suite_summary": {
            "filename": NESTYNET_SUITE_SUMMARY,
            "sha256": nestynet_info["suite_summary_sha256"],
            "bytes": nestynet_info["suite_summary_path"].stat().st_size,
        },
        "training_configuration": nestynet_info["suite_configuration"],
        "selected_equations": nestynet_info["equations"],
        "asinh_equations": nestynet_info["asinh_equations"],
    }
    if manifest.get("nestynet_models") != expected_models:
        raise RuntimeError("manifest does not describe the current Paper I NestyNet model set")
    if checkpoint_root is not None:
        current_baselines = baseline_manifest(
            checkpoint_root,
            nestynet_info["equations"],
            nestynet_info["asinh_equations"],
        )
        if manifest.get("baselines") != current_baselines:
            raise RuntimeError("manifest baseline-family hashes are stale")
    if manifest.get("metrics") != metric_info:
        raise RuntimeError("manifest hashes or metadata are stale for the metric tables")
    summary_path = output_dir / SUMMARY_FILE
    current_summary = (
        {"sha256": sha256_file(summary_path), "bytes": summary_path.stat().st_size}
        if summary_path.is_file()
        else None
    )
    if manifest.get("summary") != current_summary:
        raise RuntimeError(f"manifest hash is stale for {SUMMARY_FILE}")
    current_plots = {}
    for filename in PLOT_FILES:
        path = output_dir / filename
        if not path.is_file():
            raise RuntimeError(f"manifest hash is stale for {filename}")
        current_plots[filename] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    if manifest.get("plots") != current_plots:
        raise RuntimeError("manifest hashes or metadata are stale for the Paper I plots")
    print("Validated the self-contained accuracy tables, plots, and provenance manifest.")


def copy_paper_figures(output_dir: Path, destination: Path, *, dry_run: bool) -> None:
    destination.mkdir(parents=True, exist_ok=True) if not dry_run else None
    for filename in PLOT_FILES[:3]:
        source = output_dir / filename
        target = destination / filename
        print(f"+ copy {source} {target}")
        if not dry_run:
            shutil.copy2(source, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("validate", "nestynet", "baselines", "metrics", "plots", "finalize", "all"),
        default="all",
        help=(
            "Workflow stage. 'finalize' regenerates compact metrics/plots from existing "
            "checkpoints and never launches a trainer; 'all' performs a from-scratch run."
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--nestynet-dir",
        "--reference-dir",
        dest="nestynet_dir",
        type=Path,
        default=default_nestynet_dir(),
        help="Directory containing the 120 native Paper I NestyNet .pth checkpoints.",
    )
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--training-source-root",
        type=Path,
        default=None,
        help=(
            "Exact source tree that produced the bundled NestyNet checkpoints. "
            "For non-training stages, a bundled paper1_artifacts/training_source "
            "directory is selected automatically when present. Training stages "
            "always use the current checkout."
        ),
    )
    parser.add_argument(
        "--paper-figures-dir",
        type=Path,
        default=None,
        help="Optional directory to receive the three publication PDFs.",
    )
    parser.add_argument(
        "--fetch-data",
        action="store_true",
        help="Run the verified Zenodo downloader if required CSVs are missing.",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--force-nestynet", action="store_true")
    parser.add_argument("--force-baselines", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only the first N equations in downstream baseline/metric smoke checks "
            "after validating the complete native suite; does not limit NestyNet training."
        ),
    )
    parser.add_argument("--main-max-samples", type=int, default=5000)
    parser.add_argument("--operator-max-samples", type=int, default=5000)
    parser.add_argument("--gap-max-samples", type=int, default=5000)
    parser.add_argument("--expected-equations", type=int, default=EXPECTED_EQUATIONS)
    parser.add_argument(
        "--require-artifacts",
        action="store_true",
        help="With --stage validate, also verify tables, plots, and manifest.",
    )
    parser.add_argument(
        "--require-baselines",
        action="store_true",
        help="With artifact validation, also re-hash the unbundled baseline checkpoints.",
    )
    parser.add_argument(
        "--require-release-manifest",
        action="store_true",
        help=(
            "With --stage validate, require and verify the dual training/release "
            "identity manifest beside derivative_results/."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.stage == "nestynet" and args.limit is not None:
        parser.error(
            "--limit does not apply to the declared NestyNet suite; use "
            "run_aifeyn_suite.py --limit N with a separate output directory for a trainer smoke test"
        )
    if args.require_baselines and not args.require_artifacts:
        parser.error("--require-baselines requires --require-artifacts")
    if args.require_release_manifest and (
        args.stage != "validate" or not args.require_artifacts
    ):
        parser.error(
            "--require-release-manifest requires --stage validate "
            "--require-artifacts"
        )
    return args


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    nestynet_dir = args.nestynet_dir.expanduser().resolve()
    checkpoint_root = args.checkpoint_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    bundled_training_source = (
        PROJECT_ROOT / "paper1_artifacts" / "training_source"
    )
    if args.stage in {"nestynet", "all"}:
        if args.training_source_root is not None:
            requested_training_source = (
                args.training_source_root.expanduser().resolve()
            )
            if requested_training_source != PROJECT_ROOT:
                raise RuntimeError(
                    "Paper I training stages must bind checkpoints to the current "
                    f"checkout ({PROJECT_ROOT}), not {requested_training_source}"
                )
        training_source_root = PROJECT_ROOT
    elif args.training_source_root is not None:
        training_source_root = args.training_source_root.expanduser().resolve()
    elif bundled_training_source.is_dir():
        training_source_root = bundled_training_source.resolve()
    else:
        training_source_root = PROJECT_ROOT

    if not training_source_root.is_dir():
        raise FileNotFoundError(
            f"Paper I training source root not found: {training_source_root}"
        )

    if args.stage in {"nestynet", "all"}:
        prepare_nestynet_training_data(
            data_dir,
            expected_equations=args.expected_equations,
            fetch_data=args.fetch_data,
            dry_run=args.dry_run,
        )
        train_nestynet_suite(
            data_dir,
            nestynet_dir,
            jobs=args.jobs,
            force=args.force_nestynet,
            dry_run=args.dry_run,
        )
        if args.stage == "nestynet":
            if args.dry_run:
                return 0

    nestynet_info = validate_nestynet_models(
        nestynet_dir,
        data_dir,
        training_source_root=training_source_root,
        expected_equations=args.expected_equations,
        limit=args.limit,
        fetch_data=args.fetch_data,
        dry_run=args.dry_run,
        require_portable_paths=args.stage not in {"nestynet", "all"},
    )

    if args.stage in {"plots", "finalize", "all", "nestynet"} and not args.dry_run:
        canonicalize_nestynet_paths(nestynet_dir, nestynet_info["all_model_paths"])
        nestynet_info = validate_nestynet_models(
            nestynet_dir,
            data_dir,
            training_source_root=training_source_root,
            expected_equations=args.expected_equations,
            limit=args.limit,
            fetch_data=False,
            dry_run=False,
            require_portable_paths=True,
        )

    if args.stage == "nestynet":
        return 0

    if args.stage == "validate":
        if args.require_artifacts:
            metric_info = validate_metrics(output_dir, nestynet_info["equations"])
            validate_manifest(
                output_dir,
                nestynet_info,
                metric_info,
                checkpoint_root=checkpoint_root if args.require_baselines else None,
            )
            release_manifest_path = (
                output_dir.parent / "paper1_release_manifest.json"
            )
            if release_manifest_path.is_file():
                validate_dual_identity_release_manifest(
                    release_manifest_path,
                    release_root=PROJECT_ROOT,
                    training_source_root=training_source_root,
                )
            elif args.require_release_manifest:
                raise FileNotFoundError(
                    f"missing Paper I dual-identity release manifest: "
                    f"{release_manifest_path}"
                )
        return 0

    if not args.dry_run:
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in {"baselines", "all"}:
        train_baselines(
            data_dir,
            checkpoint_root,
            nestynet_info["equations"],
            nestynet_info["asinh_equations"],
            jobs=args.jobs,
            force=args.force_baselines,
            dry_run=args.dry_run,
        )
        if args.stage == "baselines":
            return 0

    if args.stage in {"metrics", "finalize", "all"}:
        for command in metric_commands(
            data_dir,
            nestynet_dir,
            checkpoint_root,
            output_dir,
            max_equations=args.limit,
            main_max_samples=args.main_max_samples,
            operator_max_samples=args.operator_max_samples,
            gap_max_samples=args.gap_max_samples,
        ):
            run_command(command, dry_run=args.dry_run)
        if not args.dry_run:
            for filename in METRIC_FILES:
                canonicalize_metric_paths(output_dir / filename)
        if args.stage == "metrics":
            if not args.dry_run:
                validate_metrics(output_dir, nestynet_info["equations"])
                write_accuracy_summary(output_dir)
            return 0

    if args.stage in {"plots", "finalize", "all"}:
        if not args.dry_run:
            for filename in METRIC_FILES:
                canonicalize_metric_paths(output_dir / filename)
        metric_info = {} if args.dry_run else validate_metrics(
            output_dir, nestynet_info["equations"]
        )
        summary_info = {} if args.dry_run else write_accuracy_summary(output_dir)
        if not args.dry_run:
            mpl_cache = output_dir / ".mpl-cache"
            mpl_cache.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
        generate_plots(output_dir, dry_run=args.dry_run)
        if args.dry_run:
            if args.paper_figures_dir is not None:
                copy_paper_figures(output_dir, args.paper_figures_dir.resolve(), dry_run=True)
            return 0
        manifest = build_manifest(
            output_dir,
            checkpoint_root,
            nestynet_info,
            metric_info,
            summary_info,
        )
        write_manifest(output_dir / "paper1_accuracy_manifest.json", manifest)
        validate_manifest(output_dir, nestynet_info, metric_info)
        if args.paper_figures_dir is not None:
            copy_paper_figures(output_dir, args.paper_figures_dir.resolve(), dry_run=False)

    print("Paper I accuracy artifacts are complete and self-contained in NestyNet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
