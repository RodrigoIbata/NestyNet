# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Benchmark plain, canonical-init, canonical-prior, and prior-decay fits on AI Feynman datasets.

Recommended usage for a full sweep is the parallel wrapper:

    bash examples/canonical_prior/run_benchmark_all.sh --max-iters 2000

This script is the single-worker entry point used by that wrapper. It writes
its ``rows.jsonl`` and ``summary.csv`` outputs directly, so it should not be
launched concurrently by multiple workers against the same output directory.
Parallel execution is handled by per-dataset worker directories plus a merge
step in ``merge_benchmark_results.py``.

This script evaluates eight variants on the available ``pb000``-``pb119`` CSVs:

1. single-layer
2. single-layer + canonical init
3. single-layer + canonical init + prior
4. single-layer + canonical init + prior with a smooth 800->1000 cosine decay to zero
5. dual-layer
6. dual-layer + canonical init
7. dual-layer + canonical init + prior
8. dual-layer + canonical init + prior with a smooth 800->1000 cosine decay to zero

For each run, the script records the best validation *data* MSE-like score
reported by ``lm_optimizer.latest_loss_metrics()["val_data_mean_loss"]`` over a
fixed iteration budget. In evidence mode this is the comparable metric because
the LM headline objective and the evidence diagnostic suffix can differ while
segment priors are still active.

By default, datasets with target dynamic range above 4 decades are excluded to
match the current symbolic-regression practice for high-dynamic-range targets.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

import nestynet
from examples.fitting import (
    fit_canonical_priors,
    fit_dual,
    fit_dual_canonical_priors,
    fit_simple,
)
from nestynet.default_setup import initialize_environment

PB_RE = re.compile(r"^(pb(?P<num>\d{3}))(?:_|$)")
DEFAULT_VARIANTS = (
    "single_plain",
    "single_canonical",
    "single_canonical_prior",
    "single_canonical_prior_decay",
    "dual_plain",
    "dual_canonical",
    "dual_canonical_prior",
    "dual_canonical_prior_decay",
)

DUAL_PRIOR_DECAY_START = 800
DUAL_PRIOR_DECAY_END = 1000
DUAL_PRIOR_DECAY_SHAPE = "cosine"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Directory containing AI Feynman CSVs.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help=(
            "Optional dataset selectors. Accepts pb ids like 'pb028', dataset stems, "
            "filenames, or explicit paths."
        ),
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=list(DEFAULT_VARIANTS),
        choices=list(DEFAULT_VARIANTS),
        help="Subset of benchmark variants to run.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=2000,
        help="Maximum number of LM iterations to run per fit.",
    )
    parser.add_argument(
        "--single-segments",
        type=int,
        default=20,
        help="Target segment count for single-layer runs before any parameter-cap throttling.",
    )
    parser.add_argument(
        "--dual-segments",
        type=int,
        default=16,
        help="Target segment count for dual-layer runs before any parameter-cap throttling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed reset before every fit.",
    )
    parser.add_argument(
        "--nparam-max",
        type=int,
        default=4000,
        help="SR-style parameter cap used to throttle segment counts; set <= 0 to disable.",
    )
    parser.add_argument(
        "--max-y-log-dynamic-range",
        type=float,
        default=4.0,
        help="Exclude datasets whose |y| dynamic range exceeds this many decades.",
    )
    parser.add_argument(
        "--include-high-dynamic-range",
        action="store_true",
        help="Disable the high-dynamic-range exclusion.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "examples" / "canonical_prior" / "results",
        help="Directory for JSONL, CSV, and run logs.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="aifeynman_canonical_prior_benchmark",
        help="Prefix for output files written under output-dir.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore compatible existing rows and rerun everything.",
    )
    parser.add_argument(
        "--show-run-stdout",
        action="store_true",
        help="Print per-run stdout/stderr instead of redirecting to log files.",
    )
    return parser.parse_args()


def discover_datasets(data_dir: Path) -> list[dict[str, Any]]:
    datasets: list[dict[str, Any]] = []
    for path in sorted(data_dir.glob("pb*_data.csv")):
        match = PB_RE.match(path.name)
        if match is None:
            continue
        pb_num = int(match.group("num"))
        if not (0 <= pb_num <= 119):
            continue
        datasets.append(
            {
                "pb_id": match.group(1),
                "pb_num": pb_num,
                "dataset_stem": path.stem,
                "filepath": path.resolve(),
            }
        )
    return datasets


def select_datasets(all_datasets: list[dict[str, Any]], selectors: list[str] | None) -> list[dict[str, Any]]:
    if not selectors:
        return all_datasets

    by_stem = {row["dataset_stem"]: row for row in all_datasets}
    by_name = {Path(row["filepath"]).name: row for row in all_datasets}
    by_id: dict[str, list[dict[str, Any]]] = {}
    for row in all_datasets:
        by_id.setdefault(row["pb_id"], []).append(row)

    selected: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for token in selectors:
        tok_path = Path(token)
        resolved = tok_path.resolve() if tok_path.exists() else None
        matches: list[dict[str, Any]] = []
        if resolved is not None:
            matches = [row for row in all_datasets if Path(row["filepath"]) == resolved]
        elif token in by_stem:
            matches = [by_stem[token]]
        elif token in by_name:
            matches = [by_name[token]]
        elif token in by_id:
            matches = sorted(by_id[token], key=lambda row: str(row["filepath"]))
        else:
            raise ValueError(f"Unknown dataset selector: {token!r}")

        for row in matches:
            path = Path(row["filepath"])
            if path in seen_paths:
                continue
            seen_paths.add(path)
            selected.append(row)
    return selected


def compute_dataset_stats(filepath: Path) -> dict[str, Any]:
    _x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(str(filepath))
    y = np.asarray(y_data, dtype=np.float64).reshape(-1)
    nyvars = int(y_data.shape[1]) if getattr(y_data, "ndim", 1) > 1 else 1
    if y.size == 0:
        return {"num_x_vars": int(nxvars), "num_y_vars": nyvars, "y_log_dynamic_range_decades": 0.0}
    y = y[np.isfinite(y)]
    if y.size == 0:
        return {"num_x_vars": int(nxvars), "num_y_vars": nyvars, "y_log_dynamic_range_decades": 0.0}
    y_abs = np.abs(y)
    positive = y_abs[y_abs > 0.0]
    if positive.size == 0:
        return {"num_x_vars": int(nxvars), "num_y_vars": nyvars, "y_log_dynamic_range_decades": 0.0}
    y_abs_max = float(np.max(positive))
    y_abs_min_nonzero = float(np.min(positive))
    if y_abs_max <= 0.0 or y_abs_min_nonzero <= 0.0:
        return {"num_x_vars": int(nxvars), "num_y_vars": nyvars, "y_log_dynamic_range_decades": 0.0}
    return {
        "num_x_vars": int(nxvars),
        "num_y_vars": nyvars,
        "y_log_dynamic_range_decades": float(np.log10(y_abs_max) - np.log10(y_abs_min_nonzero)),
    }


def make_single_cfg(iter_info: int) -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        iter_info=max(1, int(iter_info)),
    )


def make_dual_cfg(iter_info: int) -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        iter_info=max(1, int(iter_info)),
        chisq_tol=1e-10,
    )


def make_single_evidence_cfg(enabled: bool) -> nestynet.optimizer.EvidenceConfig:
    cfg = fit_canonical_priors._make_prior_only_evidence_config()
    cfg.enabled = bool(enabled)
    return cfg


def make_dual_evidence_cfg(enabled: bool) -> nestynet.optimizer.EvidenceConfig:
    cfg = fit_dual_canonical_priors._make_prior_only_evidence_config()
    cfg.enabled = bool(enabled)
    return cfg


def decay_multiplier(it: int, *, start: int, end: int, shape: str) -> float:
    it_i = int(it)
    start_i = int(start)
    end_i = int(end)
    if end_i < start_i:
        raise ValueError("decay end must be >= decay start")
    if it_i <= start_i:
        return 1.0
    if it_i >= end_i:
        return 0.0
    width = max(1, end_i - start_i)
    t = float(it_i - start_i) / float(width)
    t = min(max(t, 0.0), 1.0)
    shape_l = str(shape).strip().lower()
    if shape_l == "linear":
        return 1.0 - t
    if shape_l == "smoothstep":
        s = t * t * (3.0 - 2.0 * t)
        return 1.0 - s
    if shape_l == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * t))
    raise ValueError(f"Unknown decay shape: {shape!r}")


def variant_arch(variant: str) -> str:
    if variant.startswith("single_"):
        return "single"
    if variant.startswith("dual_"):
        return "dual"
    raise ValueError(f"Unknown variant prefix: {variant}")


def normalize_nparam_max(value: int | None) -> int | None:
    if value is None:
        return None
    value_i = int(value)
    return None if value_i <= 0 else value_i


_PARAM_COUNT_EST_CACHE: dict[tuple[str, int, int, int], int] = {}


def estimate_param_count(architecture: str, nxvars: int, nyvars: int, num_segments: int) -> int:
    key = (str(architecture), int(nxvars), int(nyvars), int(num_segments))
    cached = _PARAM_COUNT_EST_CACHE.get(key)
    if cached is not None:
        return cached

    device = torch.device("cpu")
    if architecture == "single":
        model = nestynet.nets.NestyNet_Model(
            fit_simple.model_base_name,
            int(nyvars),
            int(nxvars),
            int(num_segments),
            fit_simple.Gmodel_scale,
            torch.float64,
            device,
        )
        est = int(sum(p.numel() for p in model.parameters()))
    elif architecture == "dual":
        nout_mid = int(nxvars) + 2
        model1 = nestynet.nets.NestyNet_Model(
            fit_dual.model_base_name,
            nout_mid,
            int(nxvars),
            int(num_segments),
            fit_dual.Gmodel_scale,
            torch.float64,
            device,
            seg_width=1,
        )
        model2 = nestynet.nets.NestyNet_Model(
            fit_dual.model_base_name,
            int(nyvars),
            nout_mid,
            int(num_segments),
            fit_dual.Gmodel_scale,
            torch.float64,
            device,
        )
        est = int(sum(p.numel() for p in model1.parameters()) + sum(p.numel() for p in model2.parameters()))
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    _PARAM_COUNT_EST_CACHE[key] = est
    return est


def cap_num_segments_like_sr(
    target_segments: int,
    *,
    model_size_est: int,
    nparam_max: int | None,
) -> int:
    if nparam_max is None or model_size_est <= 0 or target_segments <= 0:
        return int(target_segments)
    params_per_segment = model_size_est / float(target_segments)
    max_segments_by_param = max(1, int(nparam_max // params_per_segment))
    return int(max(1, min(int(target_segments), max_segments_by_param)))


def resolve_run_spec(
    dataset: dict[str, Any],
    variant: str,
    *,
    single_segments: int,
    dual_segments: int,
    nparam_max: int | None,
) -> dict[str, Any]:
    architecture = variant_arch(variant)
    target_num_segments = int(single_segments if architecture == "single" else dual_segments)
    nxvars = int(dataset["num_x_vars"])
    nyvars = int(dataset["num_y_vars"])
    estimated_param_count_target = estimate_param_count(architecture, nxvars, nyvars, target_num_segments)
    num_segments = cap_num_segments_like_sr(
        target_num_segments,
        model_size_est=estimated_param_count_target,
        nparam_max=nparam_max,
    )
    estimated_param_count = estimate_param_count(architecture, nxvars, nyvars, num_segments)
    return {
        "architecture": architecture,
        "canonical_init": bool("canonical" in variant),
        "prior": bool("_prior" in variant),
        "prior_decay": bool(variant.endswith("_prior_decay")),
        "prior_decay_start": (int(DUAL_PRIOR_DECAY_START) if variant.endswith("_prior_decay") else None),
        "prior_decay_end": (int(DUAL_PRIOR_DECAY_END) if variant.endswith("_prior_decay") else None),
        "prior_decay_shape": (str(DUAL_PRIOR_DECAY_SHAPE) if variant.endswith("_prior_decay") else None),
        "target_num_segments": target_num_segments,
        "num_segments": int(num_segments),
        "segment_cap_applied": bool(num_segments != target_num_segments),
        "nparam_max": None if nparam_max is None else int(nparam_max),
        "estimated_param_count_target": int(estimated_param_count_target),
        "estimated_param_count": int(estimated_param_count),
    }


def build_optimizer(variant: str, filepath: Path, max_iters: int, run_spec: dict[str, Any]):
    n_segments = int(run_spec["num_segments"])
    if variant == "single_plain":
        return fit_simple.setup(cfg=make_single_cfg(max_iters), filepath=str(filepath), num_segments_override=n_segments)
    if variant == "single_canonical":
        return fit_canonical_priors.setup(
            cfg=make_single_cfg(max_iters),
            filepath=str(filepath),
            evidence_cfg=make_single_evidence_cfg(False),
            num_segments_override=n_segments,
        )
    if variant == "single_canonical_prior":
        return fit_canonical_priors.setup(
            cfg=make_single_cfg(max_iters),
            filepath=str(filepath),
            evidence_cfg=make_single_evidence_cfg(True),
            num_segments_override=n_segments,
        )
    if variant == "single_canonical_prior_decay":
        return fit_canonical_priors.setup(
            cfg=make_single_cfg(max_iters),
            filepath=str(filepath),
            evidence_cfg=make_single_evidence_cfg(True),
            num_segments_override=n_segments,
        )
    if variant == "dual_plain":
        return fit_dual.setup(cfg=make_dual_cfg(max_iters), filepath=str(filepath), num_segments_override=n_segments)
    if variant == "dual_canonical":
        return fit_dual_canonical_priors.setup(
            cfg=make_dual_cfg(max_iters),
            filepath=str(filepath),
            evidence_cfg=make_dual_evidence_cfg(False),
            num_segments_override=n_segments,
        )
    if variant == "dual_canonical_prior":
        return fit_dual_canonical_priors.setup(
            cfg=make_dual_cfg(max_iters),
            filepath=str(filepath),
            evidence_cfg=make_dual_evidence_cfg(True),
            num_segments_override=n_segments,
        )
    if variant == "dual_canonical_prior_decay":
        return fit_dual_canonical_priors.setup(
            cfg=make_dual_cfg(max_iters),
            filepath=str(filepath),
            evidence_cfg=make_dual_evidence_cfg(True),
            num_segments_override=n_segments,
        )
    raise ValueError(f"Unknown variant: {variant}")


def variant_metadata(variant: str, run_spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "architecture": str(run_spec["architecture"]),
        "canonical_init": bool("canonical" in variant),
        "prior": bool(run_spec["prior"]),
        "prior_decay": bool(run_spec.get("prior_decay", False)),
        "prior_decay_start": run_spec.get("prior_decay_start"),
        "prior_decay_end": run_spec.get("prior_decay_end"),
        "prior_decay_shape": run_spec.get("prior_decay_shape"),
        "num_segments": int(run_spec["num_segments"]),
        "target_num_segments": int(run_spec["target_num_segments"]),
        "segment_cap_applied": bool(run_spec["segment_cap_applied"]),
        "nparam_max": None if run_spec["nparam_max"] is None else int(run_spec["nparam_max"]),
        "estimated_param_count_target": int(run_spec["estimated_param_count_target"]),
        "estimated_param_count": int(run_spec["estimated_param_count"]),
    }


def coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    try:
        value_f = float(value)
    except Exception:
        return None
    if not math.isfinite(value_f):
        return None
    return value_f


def load_existing_rows(rows_path: Path, *, config_signature: str) -> dict[tuple[str, str], dict[str, Any]]:
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if not rows_path.exists():
        return existing
    with rows_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(row.get("config_signature", "")) != str(config_signature):
                continue
            if row.get("status") != "ok":
                continue
            key = (str(row.get("dataset_stem")), str(row.get("variant")))
            existing[key] = row
    return existing


def append_row(rows_path: Path, row: dict[str, Any]) -> None:
    with rows_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def make_variant_step_hook(variant: str, lm_optimizer, run_spec: dict[str, Any]):
    if not variant.endswith("_prior_decay"):
        return None
    ctrl = getattr(lm_optimizer, "evidence_controller", None)
    if ctrl is None or not hasattr(ctrl, "set_global_prior_alpha_scale"):
        raise RuntimeError(f"Variant {variant!r} requires an evidence controller with global prior scaling support")
    start = int(run_spec["prior_decay_start"])
    end = int(run_spec["prior_decay_end"])
    shape = str(run_spec["prior_decay_shape"])

    def hook(it: int) -> None:
        scale = decay_multiplier(int(it), start=start, end=end, shape=shape)
        ctrl.set_global_prior_alpha_scale(scale, sync=False)

    return hook


def build_manifest(
    datasets: list[dict[str, Any]],
    *,
    max_y_log_dynamic_range: float,
    include_high_dynamic_range: bool,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for row in datasets:
        stats = compute_dataset_stats(Path(row["filepath"]))
        dyn = float(stats["y_log_dynamic_range_decades"])
        excluded = (not include_high_dynamic_range) and dyn > float(max_y_log_dynamic_range)
        manifest.append(
            {
                **row,
                "num_x_vars": int(stats["num_x_vars"]),
                "num_y_vars": int(stats["num_y_vars"]),
                "y_log_dynamic_range_decades": dyn,
                "excluded_high_dynamic_range": bool(excluded),
                "skip_reason": (
                    f"y_log_dynamic_range {dyn:.3f} > {float(max_y_log_dynamic_range):.3f}"
                    if excluded
                    else ""
                ),
            }
        )
    return manifest


def write_manifest(manifest_path: Path, manifest: list[dict[str, Any]]) -> None:
    fieldnames = [
        "pb_id",
        "pb_num",
        "dataset_stem",
        "filepath",
        "num_x_vars",
        "num_y_vars",
        "y_log_dynamic_range_decades",
        "excluded_high_dynamic_range",
        "skip_reason",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest:
            out = dict(row)
            out["filepath"] = str(out["filepath"])
            writer.writerow(out)


def write_summary(
    summary_path: Path,
    manifest: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    variants: list[str],
) -> None:
    row_map = {(str(row["dataset_stem"]), str(row["variant"])): row for row in rows if row.get("status") == "ok"}

    fieldnames = [
        "pb_id",
        "pb_num",
        "dataset_stem",
        "filepath",
        "num_x_vars",
        "num_y_vars",
        "y_log_dynamic_range_decades",
        "excluded_high_dynamic_range",
        "skip_reason",
        "best_variant",
        "best_val_data_mean_loss",
    ]
    for variant in variants:
        fieldnames.extend(
            [
                f"{variant}_status",
                f"{variant}_num_segments",
                f"{variant}_best_val_data_mean_loss",
                f"{variant}_best_iter",
                f"{variant}_final_val_data_mean_loss",
                f"{variant}_final_iter",
                f"{variant}_runtime_sec",
            ]
        )

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in manifest:
            out = {
                "pb_id": item["pb_id"],
                "pb_num": item["pb_num"],
                "dataset_stem": item["dataset_stem"],
                "filepath": str(item["filepath"]),
                "num_x_vars": item["num_x_vars"],
                "num_y_vars": item["num_y_vars"],
                "y_log_dynamic_range_decades": item["y_log_dynamic_range_decades"],
                "excluded_high_dynamic_range": item["excluded_high_dynamic_range"],
                "skip_reason": item["skip_reason"],
                "best_variant": "",
                "best_val_data_mean_loss": "",
            }
            best_variant = None
            best_score = None
            for variant in variants:
                row = row_map.get((item["dataset_stem"], variant))
                out[f"{variant}_status"] = "" if row is None else row.get("status", "")
                out[f"{variant}_num_segments"] = "" if row is None else row.get("num_segments")
                out[f"{variant}_best_val_data_mean_loss"] = "" if row is None else row.get("best_val_data_mean_loss")
                out[f"{variant}_best_iter"] = "" if row is None else row.get("best_iter")
                out[f"{variant}_final_val_data_mean_loss"] = "" if row is None else row.get("final_val_data_mean_loss")
                out[f"{variant}_final_iter"] = "" if row is None else row.get("final_iter")
                out[f"{variant}_runtime_sec"] = "" if row is None else row.get("runtime_sec")

                score = None if row is None else row.get("best_val_data_mean_loss")
                if score is None:
                    continue
                score_f = float(score)
                if best_score is None or score_f < best_score:
                    best_score = score_f
                    best_variant = variant

            if best_variant is not None:
                out["best_variant"] = best_variant
                out["best_val_data_mean_loss"] = best_score
            writer.writerow(out)


def run_variant(
    dataset: dict[str, Any],
    variant: str,
    *,
    run_spec: dict[str, Any],
    max_iters: int,
    seed: int,
    config_signature: str,
    log_dir: Path,
    show_run_stdout: bool,
) -> dict[str, Any]:
    filepath = Path(dataset["filepath"])
    log_path = log_dir / f"{dataset['dataset_stem']}__{variant}.log"
    meta = variant_metadata(variant, run_spec)

    initialize_environment(seed=seed)
    torch.set_grad_enabled(True)

    start = time.perf_counter()
    row: dict[str, Any] = {
        "pb_id": dataset["pb_id"],
        "pb_num": int(dataset["pb_num"]),
        "dataset_stem": dataset["dataset_stem"],
        "filepath": str(filepath),
        "variant": variant,
        "max_iters": int(max_iters),
        "seed": int(seed),
        "config_signature": str(config_signature),
        "num_x_vars": int(dataset["num_x_vars"]),
        "num_y_vars": int(dataset["num_y_vars"]),
        "y_log_dynamic_range_decades": float(dataset["y_log_dynamic_range_decades"]),
        "status": "error",
        "log_path": str(log_path),
        **meta,
    }

    stream_cm: Any
    if show_run_stdout:
        stream_cm = contextlib.nullcontext()
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream_cm = log_path.open("w", encoding="utf-8")

    lm_optimizer = None
    try:
        with stream_cm as stream:
            stdout_cm = contextlib.nullcontext() if show_run_stdout else contextlib.redirect_stdout(stream)
            stderr_cm = contextlib.nullcontext() if show_run_stdout else contextlib.redirect_stderr(stream)
            with stdout_cm, stderr_cm:
                lm_optimizer = build_optimizer(variant, filepath, max_iters, run_spec)
                before_step = make_variant_step_hook(variant, lm_optimizer, run_spec)

                best_val = None
                best_iter = None
                last_metrics = None
                final_iter = 0

                for epoch in range(int(max_iters) + 1):
                    if before_step is not None:
                        before_step(int(epoch))
                    lm_optimizer.step()
                    metrics = lm_optimizer.latest_loss_metrics()
                    last_metrics = metrics
                    final_iter = int(epoch)
                    val_data_mean = coerce_float(metrics.get("val_data_mean_loss"))
                    if val_data_mean is not None and (best_val is None or val_data_mean < best_val):
                        best_val = val_data_mean
                        best_iter = int(epoch)
                    if bool(lm_optimizer.state.get("halt", False)):
                        break

                row["best_val_data_mean_loss"] = best_val
                row["best_iter"] = best_iter
                row["final_iter"] = int(final_iter)
                row["final_val_data_mean_loss"] = None if last_metrics is None else coerce_float(last_metrics.get("val_data_mean_loss"))
                row["final_val_data_sum_loss"] = None if last_metrics is None else coerce_float(last_metrics.get("val_data_sum_loss"))
                row["val_set_chisq_final"] = coerce_float(lm_optimizer.state.get("fval_sq"))
                row["objective_is_augmented"] = None if last_metrics is None else bool(last_metrics.get("objective_is_augmented", False))
                row["val_metric_source"] = None if last_metrics is None else last_metrics.get("val_metric_source")
                row["status"] = "ok"
    except Exception as exc:
        row["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        row["traceback"] = traceback.format_exc()
    finally:
        row["runtime_sec"] = float(time.perf_counter() - start)
        del lm_optimizer
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    return row


def main() -> int:
    args = parse_args()
    nparam_max = normalize_nparam_max(args.nparam_max)
    # Keep this signature backward-compatible with earlier benchmark rows so
    # existing six-arm results remain resumable when the prior-decay arm is
    # added later into the same output directory.
    config_signature = json.dumps(
        {
            "dual_segments": int(args.dual_segments),
            "max_iters": int(args.max_iters),
            "nparam_max": nparam_max,
            "seed": int(args.seed),
            "single_segments": int(args.single_segments),
        },
        sort_keys=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = args.output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    rows_path = args.output_dir / f"{args.output_stem}.rows.jsonl"
    manifest_path = args.output_dir / f"{args.output_stem}.manifest.csv"
    summary_path = args.output_dir / f"{args.output_stem}.summary.csv"

    all_datasets = discover_datasets(args.data_dir)
    datasets = select_datasets(all_datasets, args.datasets)
    manifest = build_manifest(
        datasets,
        max_y_log_dynamic_range=float(args.max_y_log_dynamic_range),
        include_high_dynamic_range=bool(args.include_high_dynamic_range),
    )
    write_manifest(manifest_path, manifest)

    existing = {} if args.overwrite else load_existing_rows(rows_path, config_signature=config_signature)
    rows: list[dict[str, Any]] = list(existing.values())
    write_summary(summary_path, manifest, rows, list(args.variants))

    total_runs = sum(0 if item["excluded_high_dynamic_range"] else len(args.variants) for item in manifest)
    done_runs = 0
    for item in manifest:
        if item["excluded_high_dynamic_range"]:
            print(
                f"[skip] {item['dataset_stem']}: "
                f"log10-dynamic-range={item['y_log_dynamic_range_decades']:.3f} decades"
            )
            continue

        print(
            f"[dataset] {item['dataset_stem']} "
            f"(pb={item['pb_id']}, dyn={item['y_log_dynamic_range_decades']:.3f} decades)"
        )

        for variant in args.variants:
            run_spec = resolve_run_spec(
                item,
                variant,
                single_segments=int(args.single_segments),
                dual_segments=int(args.dual_segments),
                nparam_max=nparam_max,
            )
            key = (item["dataset_stem"], variant)
            if key in existing:
                done_runs += 1
                cached = existing[key]
                print(
                    f"  [resume {done_runs}/{total_runs}] {variant}: "
                    f"best={cached.get('best_val_data_mean_loss')} "
                    f"(segments={cached.get('num_segments')})"
                )
                continue

            print(f"  [run {done_runs + 1}/{total_runs}] {variant} ...")
            if run_spec["segment_cap_applied"]:
                print(
                    f"    [cap] segments {run_spec['target_num_segments']} -> {run_spec['num_segments']} "
                    f"for nparam_max={run_spec['nparam_max']} "
                    f"(est params {run_spec['estimated_param_count_target']} -> {run_spec['estimated_param_count']})"
                )
            row = run_variant(
                item,
                variant,
                run_spec=run_spec,
                max_iters=int(args.max_iters),
                seed=int(args.seed),
                config_signature=config_signature,
                log_dir=logs_dir,
                show_run_stdout=bool(args.show_run_stdout),
            )
            append_row(rows_path, row)
            if row.get("status") == "ok":
                existing[key] = row
                rows = list(existing.values())
                print(
                    f"    [ok] best={row.get('best_val_data_mean_loss')} "
                    f"at iter={row.get('best_iter')} final={row.get('final_val_data_mean_loss')} "
                    f"runtime={row.get('runtime_sec'):.1f}s"
                )
            else:
                print(f"    [error] {row.get('error')}")
            done_runs += 1
            write_summary(summary_path, manifest, rows, list(args.variants))

    print(f"[done] manifest: {manifest_path}")
    print(f"[done] rows: {rows_path}")
    print(f"[done] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
