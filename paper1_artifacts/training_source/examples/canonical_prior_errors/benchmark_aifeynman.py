# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Benchmark noisy AI Feynman fits for plain, prior-decay, and prior-decay+whitening recipes.

Recommended usage for a full sweep is the parallel wrapper:

    bash examples/canonical_prior_errors/run_benchmark_all.sh --max-iters 2000

This mirrors ``examples/canonical_prior/benchmark_aifeynman.py`` but replaces
the noiseless CSV targets with synthetic noisy observations generated from the
same clean AI Feynman CSVs. The currently implemented six variants are:

1. single-layer
2. single-layer + canonical init + prior decay
3. single-layer + canonical init + prior decay + residual whitening
4. dual-layer
5. dual-layer + canonical init + prior decay
6. dual-layer + canonical init + prior decay + residual whitening

All variants see the same noisy train/validation split for a given dataset and
seed. We pass a constant observational ``y_sigma`` to the optimiser so the
evidence machinery can use the declared noise level, but the recorded
``best_val_data_mean_loss`` is converted back to the raw validation-data MSE on
the noisy observations, not the sigma-normalised objective.

The default noise model is additive Gaussian noise with

    sigma_noise = noise_fraction * sqrt(mean(y**2))

computed per problem from the full clean CSV, matching the SRBench-style
``sigma * RMS(y)`` convention. The scale mode is still configurable so other
comparisons remain easy to run from the same driver.

For robustness across single- and dual-layer paths, the benchmark tracks the
comparison statistic using a direct forward evaluation on the noisy validation
targets each iteration rather than relying on any optimizer-internal weighted
loss normalization.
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
from nestynet.default_setup import initialize_environment, np_dtype

PB_RE = re.compile(r"^(pb(?P<num>\d{3}))(?:_|$)")
DEFAULT_VARIANTS = (
    "single_plain",
    "single_canonical_prior_decay",
    "single_canonical_prior_decay_whiten",
    "dual_plain",
    "dual_canonical_prior_decay",
    "dual_canonical_prior_decay_whiten",
)

DEFAULT_BATCH_SIZE = 2000
DEFAULT_NTRAIN = 2000
DEFAULT_NVAL = 2000

PRIOR_DECAY_START = 800
PRIOR_DECAY_END = 1000
PRIOR_DECAY_SHAPE = "cosine"


class _ProviderWithOutputs(torch.nn.Module):
    """Forward all provider calls while exposing a concrete n_outputs."""

    def __init__(self, inner: torch.nn.Module, n_outputs: int) -> None:
        super().__init__()
        self.inner = inner
        self._n_outputs_value = int(n_outputs)

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)

    @property
    def n_outputs(self) -> int:
        return int(self._n_outputs_value)

    @property
    def base_model(self):
        return self.inner.base_model

    def base_models(self):
        return [self.inner.base_model]

    def requests_primary(self, bm) -> bool:
        del bm
        return False

    def output_major(self, bm) -> bool:
        del bm
        return False

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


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
        help="Base seed used for model init and deterministic noise generation.",
    )
    parser.add_argument(
        "--nparam-max",
        type=int,
        default=4000,
        help="SR-style parameter cap used to throttle segment counts; set <= 0 to disable.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="DataLoader batch size used for the noisy train/validation splits.",
    )
    parser.add_argument(
        "--n-train",
        type=int,
        default=DEFAULT_NTRAIN,
        help="Number of clean CSV rows used for training before noise is added.",
    )
    parser.add_argument(
        "--n-val",
        type=int,
        default=DEFAULT_NVAL,
        help="Number of clean CSV rows used for validation before noise is added.",
    )
    parser.add_argument(
        "--noise-fraction",
        type=float,
        default=0.01,
        help="Relative Gaussian noise level (default 0.01 = 1%%).",
    )
    parser.add_argument(
        "--noise-scale-mode",
        choices=("rms_y", "mean_abs_y", "std_y", "abs_mean_y"),
        default="rms_y",
        help=(
            "How the per-problem clean target scale is converted into a Gaussian "
            "noise std. The default matches SRBench-style sigma * RMS(y)."
        ),
    )
    parser.add_argument(
        "--noise-scale-scope",
        choices=("all", "train", "train_val"),
        default="all",
        help="Which clean rows define the per-problem y scale used for the noise std.",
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
        "--prior-decay-start",
        type=int,
        default=PRIOR_DECAY_START,
        help="Iteration where the global prior multiplier begins to decay.",
    )
    parser.add_argument(
        "--prior-decay-end",
        type=int,
        default=PRIOR_DECAY_END,
        help="Iteration where the global prior multiplier reaches zero.",
    )
    parser.add_argument(
        "--prior-decay-shape",
        choices=("cosine", "smoothstep", "linear"),
        default=PRIOR_DECAY_SHAPE,
        help="Shape of the prior decay schedule.",
    )
    parser.add_argument(
        "--whiten-lambda-mean",
        type=float,
        default=1.0e-4,
        help="Evidence patch mean weight for the residual-whitening arm.",
    )
    parser.add_argument(
        "--whiten-lambda-slope",
        type=float,
        default=1.0e-4,
        help="Evidence patch slope weight for the residual-whitening arm.",
    )
    parser.add_argument(
        "--whiten-lambda-quad",
        type=float,
        default=0.0,
        help="Evidence patch quadratic weight for the residual-whitening arm.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "examples" / "canonical_prior_errors" / "results_0.01",
        help="Directory for JSONL, CSV, and run logs.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="aifeynman_canonical_prior_errors_benchmark",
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


def _as_numpy_2d(value: Any) -> np.ndarray:
    if hasattr(value, "to_numpy"):
        arr = value.to_numpy(dtype=np.float64, copy=True)
    else:
        arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array-like value, got shape {arr.shape}")
    return arr


def load_csv_arrays(filepath: Path) -> tuple[np.ndarray, np.ndarray, int]:
    x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(str(filepath))
    x = _as_numpy_2d(x_data)
    y = _as_numpy_2d(y_data)
    return x, y, int(nxvars)


def compute_dataset_stats(filepath: Path) -> dict[str, Any]:
    x, y, nxvars = load_csv_arrays(filepath)
    y_flat = np.asarray(y, dtype=np.float64).reshape(-1)
    nyvars = int(y.shape[1])
    if y_flat.size == 0:
        return {"num_x_vars": int(nxvars), "num_y_vars": nyvars, "y_log_dynamic_range_decades": 0.0}
    y_flat = y_flat[np.isfinite(y_flat)]
    if y_flat.size == 0:
        return {"num_x_vars": int(nxvars), "num_y_vars": nyvars, "y_log_dynamic_range_decades": 0.0}
    y_abs = np.abs(y_flat)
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


def _noise_reference_values(
    y_all: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    *,
    scope: str,
) -> np.ndarray:
    scope_l = str(scope).strip().lower()
    if scope_l == "all":
        return y_all
    if scope_l == "train":
        return y_train
    if scope_l == "train_val":
        return np.concatenate([y_train, y_val], axis=0)
    raise ValueError(f"Unknown noise_scale_scope={scope!r}")


def _noise_scale_from_values(y_ref: np.ndarray, *, mode: str) -> float:
    vals = np.asarray(y_ref, dtype=np.float64).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    mode_l = str(mode).strip().lower()
    if mode_l == "mean_abs_y":
        scale = float(np.mean(np.abs(vals)))
    elif mode_l == "std_y":
        scale = float(np.std(vals))
    elif mode_l == "rms_y":
        scale = float(np.sqrt(np.mean(vals * vals)))
    elif mode_l == "abs_mean_y":
        scale = float(abs(np.mean(vals)))
    else:
        raise ValueError(f"Unknown noise_scale_mode={mode!r}")
    return float(max(scale, 1.0e-12))


def build_noisy_problem_data(
    filepath: Path,
    *,
    n_train: int,
    n_val: int,
    seed: int,
    noise_fraction: float,
    noise_scale_mode: str,
    noise_scale_scope: str,
) -> dict[str, Any]:
    x_all, y_all, nxvars = load_csv_arrays(filepath)
    nyvars = int(y_all.shape[1])
    n_total = int(x_all.shape[0])
    if int(n_train) + int(n_val) > n_total:
        raise ValueError(
            f"Requested n_train+n_val={int(n_train) + int(n_val)} rows for {filepath.name}, "
            f"but the dataset only has {n_total} rows."
        )

    tr0 = 0
    tr1 = int(n_train)
    va0 = tr1
    va1 = int(n_train) + int(n_val)

    x_train = np.asarray(x_all[tr0:tr1], dtype=np.float64, order="C")
    y_train_clean = np.asarray(y_all[tr0:tr1], dtype=np.float64, order="C")
    x_val = np.asarray(x_all[va0:va1], dtype=np.float64, order="C")
    y_val_clean = np.asarray(y_all[va0:va1], dtype=np.float64, order="C")

    y_ref = _noise_reference_values(y_all, y_train_clean, y_val_clean, scope=noise_scale_scope)
    noise_reference_value = _noise_scale_from_values(y_ref, mode=noise_scale_mode)
    noise_std = float(max(0.0, float(noise_fraction) * float(noise_reference_value)))

    rng = np.random.default_rng(int(seed))
    train_noise = (
        np.zeros_like(y_train_clean)
        if noise_std <= 0.0
        else rng.normal(loc=0.0, scale=noise_std, size=y_train_clean.shape).astype(np.float64, copy=False)
    )
    val_noise = (
        np.zeros_like(y_val_clean)
        if noise_std <= 0.0
        else rng.normal(loc=0.0, scale=noise_std, size=y_val_clean.shape).astype(np.float64, copy=False)
    )
    y_train_noisy = np.asarray(y_train_clean + train_noise, dtype=np.float64, order="C")
    y_val_noisy = np.asarray(y_val_clean + val_noise, dtype=np.float64, order="C")

    sigma_train = None
    sigma_val = None
    if noise_std > 0.0:
        sigma_train = np.full_like(y_train_noisy, noise_std, dtype=np.float64)
        sigma_val = np.full_like(y_val_noisy, noise_std, dtype=np.float64)

    return {
        "filepath": str(filepath),
        "num_x_vars": int(nxvars),
        "num_y_vars": int(nyvars),
        "x_train": x_train,
        "y_train_clean": y_train_clean,
        "y_train_noisy": y_train_noisy,
        "y_sigma_train": sigma_train,
        "x_val": x_val,
        "y_val_clean": y_val_clean,
        "y_val_noisy": y_val_noisy,
        "y_sigma_val": sigma_val,
        "noise_fraction": float(noise_fraction),
        "noise_scale_mode": str(noise_scale_mode),
        "noise_scale_scope": str(noise_scale_scope),
        "noise_reference_value": float(noise_reference_value),
        "noise_std": float(noise_std),
    }


def _make_array_loader(
    x_data: np.ndarray,
    y_data: np.ndarray,
    *,
    nxvars: int,
    batch_size: int,
    y_sigma_data: np.ndarray | None,
):
    dataset = nestynet.dataloader.PhysDataset(
        mode="all",
        X_data=x_data,
        y_data=y_data,
        y_sigma_data=y_sigma_data,
        Nxvars=int(nxvars),
        np_dtype=np_dtype,
        use_cache=False,
    )
    bs = max(1, min(int(batch_size), len(dataset)))
    return torch.utils.data.DataLoader(dataset, batch_size=bs, shuffle=False, drop_last=False)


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
        chisq_tol=1.0e-10,
    )


def make_single_evidence_cfg(*, whitening: bool, args: argparse.Namespace) -> nestynet.optimizer.EvidenceConfig:
    cfg = fit_canonical_priors._make_prior_only_evidence_config()
    cfg.enabled = True
    if whitening:
        cfg.patch_include_mean = True
        cfg.patch_include_slope = True
        cfg.patch_include_quad = bool(abs(float(args.whiten_lambda_quad)) > 0.0)
        cfg.lambda_mean = float(args.whiten_lambda_mean)
        cfg.lambda_slope = float(args.whiten_lambda_slope)
        cfg.lambda_quad = float(args.whiten_lambda_quad)
    return cfg


def make_dual_evidence_cfg(*, whitening: bool, args: argparse.Namespace) -> nestynet.optimizer.EvidenceConfig:
    cfg = fit_dual_canonical_priors._make_prior_only_evidence_config()
    cfg.enabled = True
    if whitening:
        cfg.patch_include_mean = True
        cfg.patch_include_slope = True
        cfg.patch_include_quad = bool(abs(float(args.whiten_lambda_quad)) > 0.0)
        cfg.lambda_mean = float(args.whiten_lambda_mean)
        cfg.lambda_slope = float(args.whiten_lambda_slope)
        cfg.lambda_quad = float(args.whiten_lambda_quad)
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
    args: argparse.Namespace,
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
        "prior": bool("prior" in variant),
        "prior_decay": bool("prior_decay" in variant),
        "residual_whitening": bool(variant.endswith("_whiten")),
        "prior_decay_start": (int(args.prior_decay_start) if "prior_decay" in variant else None),
        "prior_decay_end": (int(args.prior_decay_end) if "prior_decay" in variant else None),
        "prior_decay_shape": (str(args.prior_decay_shape) if "prior_decay" in variant else None),
        "target_num_segments": target_num_segments,
        "num_segments": int(num_segments),
        "segment_cap_applied": bool(num_segments != target_num_segments),
        "nparam_max": None if nparam_max is None else int(nparam_max),
        "estimated_param_count_target": int(estimated_param_count_target),
        "estimated_param_count": int(estimated_param_count),
    }


def _build_single_optimizer(
    problem_data: dict[str, Any],
    *,
    n_segments: int,
    cfg: nestynet.optimizer.LMConfig,
    evidence_cfg: nestynet.optimizer.EvidenceConfig | None,
    batch_size: int,
    run_canonical_init: bool,
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {fit_simple.dtype}")
    print("Number of x variables: ", problem_data["num_x_vars"])
    print("Number of y variables: ", problem_data["num_y_vars"])
    print("Number of variables output by non-linear function: ", problem_data["num_y_vars"])

    model = nestynet.nets.NestyNet_Model(
        fit_simple.model_base_name,
        int(problem_data["num_y_vars"]),
        int(problem_data["num_x_vars"]),
        int(n_segments),
        fit_simple.Gmodel_scale,
        fit_simple.dtype,
        device,
    ).to(device).to(fit_simple.dtype)

    datagen_train_noshuffle = _make_array_loader(
        problem_data["x_train"],
        problem_data["y_train_noisy"],
        nxvars=int(problem_data["num_x_vars"]),
        batch_size=int(batch_size),
        y_sigma_data=problem_data["y_sigma_train"],
    )
    datagen_val_noshuffle = _make_array_loader(
        problem_data["x_val"],
        problem_data["y_val_noisy"],
        nxvars=int(problem_data["num_x_vars"]),
        batch_size=int(batch_size),
        y_sigma_data=problem_data["y_sigma_val"],
    )

    print(
        "Size of datasets: training: ",
        len(datagen_train_noshuffle.dataset),
        " validation: ",
        len(datagen_val_noshuffle.dataset),
    )

    params = list(model.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(int(n_segments)),
                block_size_target=fit_simple.block_size_target,
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )

        return factory

    opt_kwargs: dict[str, Any] = {}
    if evidence_cfg is not None:
        opt_kwargs["evidence_cfg"] = evidence_cfg

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [seg_factory(datagen_train_noshuffle)],
        residual_module_factories_val=[seg_factory(datagen_val_noshuffle)],
        cfg=cfg,
        **opt_kwargs,
    )

    if run_canonical_init:
        fit_canonical_priors._canonical_init_and_anchor(
            model,
            lm_optimizer,
            datagen_train_noshuffle,
            device,
            int(n_segments),
        )
    return lm_optimizer, model


def _build_dual_optimizer(
    problem_data: dict[str, Any],
    *,
    n_segments: int,
    cfg: nestynet.optimizer.LMConfig,
    evidence_cfg: nestynet.optimizer.EvidenceConfig | None,
    batch_size: int,
    run_canonical_init: bool,
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {fit_dual.dtype}")
    print("Number of x variables: ", problem_data["num_x_vars"])
    print("Number of y variables: ", problem_data["num_y_vars"])
    print("Number of variables output by non-linear function: ", problem_data["num_y_vars"])

    nout_mid = int(problem_data["num_x_vars"]) + 2
    model1 = nestynet.nets.NestyNet_Model(
        fit_dual.model_base_name,
        nout_mid,
        int(problem_data["num_x_vars"]),
        int(n_segments),
        fit_dual.Gmodel_scale,
        fit_dual.dtype,
        device,
        seg_width=1,
    ).to(device).to(fit_dual.dtype)
    model2 = nestynet.nets.NestyNet_Model(
        fit_dual.model_base_name,
        int(problem_data["num_y_vars"]),
        nout_mid,
        int(n_segments),
        fit_dual.Gmodel_scale,
        fit_dual.dtype,
        device,
    ).to(device).to(fit_dual.dtype)

    datagen_train_noshuffle = _make_array_loader(
        problem_data["x_train"],
        problem_data["y_train_noisy"],
        nxvars=int(problem_data["num_x_vars"]),
        batch_size=int(batch_size),
        y_sigma_data=problem_data["y_sigma_train"],
    )
    datagen_val_noshuffle = _make_array_loader(
        problem_data["x_val"],
        problem_data["y_val_noisy"],
        nxvars=int(problem_data["num_x_vars"]),
        batch_size=int(batch_size),
        y_sigma_data=problem_data["y_sigma_val"],
    )

    print(
        "Size of datasets: training: ",
        len(datagen_train_noshuffle.dataset),
        " validation: ",
        len(datagen_val_noshuffle.dataset),
    )

    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(int(n_segments)),
        block_size_target=None,
        shuffle_parameters=fit_dual_canonical_priors.shuffle_parameters,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(int(n_segments)),
        block_size_target=fit_dual_canonical_priors.block_size_target,
        shuffle_parameters=fit_dual_canonical_priors.shuffle_parameters,
    )
    adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    provider = _ProviderWithOutputs(adapt, int(problem_data["num_y_vars"]))
    params = list(provider.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[provider],
                dataloader=dataloader,
                device=device,
            )

        return factory

    opt_kwargs: dict[str, Any] = {}
    if evidence_cfg is not None:
        opt_kwargs["evidence_cfg"] = evidence_cfg

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [seg_factory(datagen_train_noshuffle)],
        residual_module_factories_val=[seg_factory(datagen_val_noshuffle)],
        cfg=cfg,
        **opt_kwargs,
    )

    if run_canonical_init:
        fit_dual_canonical_priors._canonical_init_and_anchor_dual(
            model1,
            model2,
            adapt,
            lm_optimizer,
            datagen_train_noshuffle,
            device,
        )
    return lm_optimizer, provider


def build_optimizer(
    variant: str,
    problem_data: dict[str, Any],
    *,
    run_spec: dict[str, Any],
    batch_size: int,
    args: argparse.Namespace,
):
    n_segments = int(run_spec["num_segments"])
    architecture = str(run_spec["architecture"])
    if architecture == "single":
        cfg = make_single_cfg(args.max_iters)
    elif architecture == "dual":
        cfg = make_dual_cfg(args.max_iters)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    evidence_cfg = None
    run_canonical_init = False
    if variant == "single_plain":
        return _build_single_optimizer(
            problem_data,
            n_segments=n_segments,
            cfg=cfg,
            evidence_cfg=None,
            batch_size=batch_size,
            run_canonical_init=False,
        )
    if variant == "single_canonical_prior_decay":
        evidence_cfg = make_single_evidence_cfg(whitening=False, args=args)
        run_canonical_init = True
        return _build_single_optimizer(
            problem_data,
            n_segments=n_segments,
            cfg=cfg,
            evidence_cfg=evidence_cfg,
            batch_size=batch_size,
            run_canonical_init=run_canonical_init,
        )
    if variant == "single_canonical_prior_decay_whiten":
        evidence_cfg = make_single_evidence_cfg(whitening=True, args=args)
        run_canonical_init = True
        return _build_single_optimizer(
            problem_data,
            n_segments=n_segments,
            cfg=cfg,
            evidence_cfg=evidence_cfg,
            batch_size=batch_size,
            run_canonical_init=run_canonical_init,
        )
    if variant == "dual_plain":
        return _build_dual_optimizer(
            problem_data,
            n_segments=n_segments,
            cfg=cfg,
            evidence_cfg=None,
            batch_size=batch_size,
            run_canonical_init=False,
        )
    if variant == "dual_canonical_prior_decay":
        evidence_cfg = make_dual_evidence_cfg(whitening=False, args=args)
        run_canonical_init = True
        return _build_dual_optimizer(
            problem_data,
            n_segments=n_segments,
            cfg=cfg,
            evidence_cfg=evidence_cfg,
            batch_size=batch_size,
            run_canonical_init=run_canonical_init,
        )
    if variant == "dual_canonical_prior_decay_whiten":
        evidence_cfg = make_dual_evidence_cfg(whitening=True, args=args)
        run_canonical_init = True
        return _build_dual_optimizer(
            problem_data,
            n_segments=n_segments,
            cfg=cfg,
            evidence_cfg=evidence_cfg,
            batch_size=batch_size,
            run_canonical_init=run_canonical_init,
        )
    raise ValueError(f"Unknown variant: {variant}")


def variant_metadata(variant: str, run_spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "architecture": str(run_spec["architecture"]),
        "canonical_init": bool(run_spec["canonical_init"]),
        "prior": bool(run_spec["prior"]),
        "prior_decay": bool(run_spec.get("prior_decay", False)),
        "residual_whitening": bool(run_spec.get("residual_whitening", False)),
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


def _predictor_device_dtype(predictor) -> tuple[torch.device, torch.dtype]:
    first_param = next(iter(predictor.parameters()))
    return first_param.device, first_param.dtype


def _direct_mean_squared_error(
    predictor,
    x_data: np.ndarray,
    y_data: np.ndarray,
) -> float:
    device, dtype = _predictor_device_dtype(predictor)
    with torch.no_grad():
        x_t = torch.as_tensor(x_data, device=device, dtype=dtype)
        y_t = torch.as_tensor(y_data, device=device, dtype=dtype)
        pred = predictor(x_t)
        return float(torch.mean((pred - y_t) ** 2).item())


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
    if not bool(run_spec.get("prior_decay", False)):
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
                "noise_fraction": "",
                "noise_scale_mode": "",
                "noise_scale_scope": "",
                "noise_reference_value": "",
                "noise_std": "",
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
        "noise_fraction",
        "noise_scale_mode",
        "noise_scale_scope",
        "noise_reference_value",
        "noise_std",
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
        "noise_fraction",
        "noise_scale_mode",
        "noise_scale_scope",
        "noise_reference_value",
        "noise_std",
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
                "noise_fraction": item.get("noise_fraction", ""),
                "noise_scale_mode": item.get("noise_scale_mode", ""),
                "noise_scale_scope": item.get("noise_scale_scope", ""),
                "noise_reference_value": item.get("noise_reference_value", ""),
                "noise_std": item.get("noise_std", ""),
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
    problem_data: dict[str, Any],
    run_spec: dict[str, Any],
    batch_size: int,
    seed: int,
    config_signature: str,
    log_dir: Path,
    show_run_stdout: bool,
    args: argparse.Namespace,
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
        "max_iters": int(args.max_iters),
        "seed": int(seed),
        "config_signature": str(config_signature),
        "num_x_vars": int(dataset["num_x_vars"]),
        "num_y_vars": int(dataset["num_y_vars"]),
        "y_log_dynamic_range_decades": float(dataset["y_log_dynamic_range_decades"]),
        "noise_fraction": float(problem_data["noise_fraction"]),
        "noise_scale_mode": str(problem_data["noise_scale_mode"]),
        "noise_scale_scope": str(problem_data["noise_scale_scope"]),
        "noise_reference_value": float(problem_data["noise_reference_value"]),
        "noise_std": float(problem_data["noise_std"]),
        "n_train": int(problem_data["x_train"].shape[0]),
        "n_val": int(problem_data["x_val"].shape[0]),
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
    predictor = None
    try:
        with stream_cm as stream:
            stdout_cm = contextlib.nullcontext() if show_run_stdout else contextlib.redirect_stdout(stream)
            stderr_cm = contextlib.nullcontext() if show_run_stdout else contextlib.redirect_stderr(stream)
            with stdout_cm, stderr_cm:
                lm_optimizer, predictor = build_optimizer(
                    variant,
                    problem_data,
                    run_spec=run_spec,
                    batch_size=int(batch_size),
                    args=args,
                )
                before_step = make_variant_step_hook(variant, lm_optimizer, run_spec)

                best_val = None
                best_iter = None
                best_val_weighted = None
                last_metrics = None
                final_iter = 0
                last_direct_noisy = None

                for epoch in range(int(args.max_iters) + 1):
                    if before_step is not None:
                        before_step(int(epoch))
                    lm_optimizer.step()
                    metrics = lm_optimizer.latest_loss_metrics()
                    last_metrics = metrics
                    final_iter = int(epoch)
                    val_weighted = coerce_float(metrics.get("val_data_mean_loss"))
                    val_direct_noisy = _direct_mean_squared_error(
                        predictor,
                        problem_data["x_val"],
                        problem_data["y_val_noisy"],
                    )
                    last_direct_noisy = float(val_direct_noisy)
                    if best_val is None or float(val_direct_noisy) < best_val:
                        best_val = float(val_direct_noisy)
                        best_iter = int(epoch)
                        best_val_weighted = val_weighted
                    if bool(lm_optimizer.state.get("halt", False)):
                        break

                row["best_val_data_mean_loss"] = best_val
                row["best_val_weighted_mean_loss"] = best_val_weighted
                row["best_iter"] = best_iter
                row["final_iter"] = int(final_iter)
                row["final_val_weighted_mean_loss"] = None if last_metrics is None else coerce_float(last_metrics.get("val_data_mean_loss"))
                row["final_val_data_mean_loss"] = last_direct_noisy
                row["final_val_data_sum_loss"] = (
                    None
                    if row["final_val_data_mean_loss"] is None
                    else float(row["final_val_data_mean_loss"]) * float(problem_data["x_val"].shape[0] * problem_data["num_y_vars"])
                )
                row["final_val_weighted_sum_loss"] = None if last_metrics is None else coerce_float(last_metrics.get("val_data_sum_loss"))
                row["val_set_chisq_final"] = coerce_float(lm_optimizer.state.get("fval_sq"))
                row["objective_is_augmented"] = None if last_metrics is None else bool(last_metrics.get("objective_is_augmented", False))
                row["val_metric_source"] = None if last_metrics is None else last_metrics.get("val_metric_source")

                if predictor is not None:
                    device, dtype = _predictor_device_dtype(predictor)
                    with torch.no_grad():
                        x_val = torch.as_tensor(problem_data["x_val"], device=device, dtype=dtype)
                        y_val_clean = torch.as_tensor(problem_data["y_val_clean"], device=device, dtype=dtype)
                        y_val_noisy = torch.as_tensor(problem_data["y_val_noisy"], device=device, dtype=dtype)
                        pred_val = predictor(x_val)
                        row["final_val_clean_mean_loss"] = float(torch.mean((pred_val - y_val_clean) ** 2).item())
                        row["final_val_noisy_direct_mean_loss"] = float(torch.mean((pred_val - y_val_noisy) ** 2).item())

                row["status"] = "ok"
    except Exception as exc:
        row["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        row["traceback"] = traceback.format_exc()
    finally:
        row["runtime_sec"] = float(time.perf_counter() - start)
        del predictor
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
    config_signature = json.dumps(
        {
            "batch_size": int(args.batch_size),
            "dual_segments": int(args.dual_segments),
            "max_iters": int(args.max_iters),
            "metric_tracking": "direct_noisy_val_mse_v2",
            "n_train": int(args.n_train),
            "n_val": int(args.n_val),
            "noise_fraction": float(args.noise_fraction),
            "noise_scale_mode": str(args.noise_scale_mode),
            "noise_scale_scope": str(args.noise_scale_scope),
            "nparam_max": nparam_max,
            "prior_decay_end": int(args.prior_decay_end),
            "prior_decay_shape": str(args.prior_decay_shape),
            "prior_decay_start": int(args.prior_decay_start),
            "seed": int(args.seed),
            "single_segments": int(args.single_segments),
            "whiten_lambda_mean": float(args.whiten_lambda_mean),
            "whiten_lambda_slope": float(args.whiten_lambda_slope),
            "whiten_lambda_quad": float(args.whiten_lambda_quad),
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

    problem_data_by_stem: dict[str, dict[str, Any]] = {}
    for item in manifest:
        if item["excluded_high_dynamic_range"]:
            continue
        noise_seed = int(args.seed) + 1000 * int(item["pb_num"]) + 17
        pdata = build_noisy_problem_data(
            Path(item["filepath"]),
            n_train=int(args.n_train),
            n_val=int(args.n_val),
            seed=noise_seed,
            noise_fraction=float(args.noise_fraction),
            noise_scale_mode=str(args.noise_scale_mode),
            noise_scale_scope=str(args.noise_scale_scope),
        )
        problem_data_by_stem[item["dataset_stem"]] = pdata
        item["noise_fraction"] = float(pdata["noise_fraction"])
        item["noise_scale_mode"] = str(pdata["noise_scale_mode"])
        item["noise_scale_scope"] = str(pdata["noise_scale_scope"])
        item["noise_reference_value"] = float(pdata["noise_reference_value"])
        item["noise_std"] = float(pdata["noise_std"])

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

        problem_data = problem_data_by_stem[item["dataset_stem"]]
        print(
            f"[dataset] {item['dataset_stem']} "
            f"(pb={item['pb_id']}, dyn={item['y_log_dynamic_range_decades']:.3f} decades, "
            f"noise_std={float(problem_data['noise_std']):.6g})"
        )

        for variant in args.variants:
            run_spec = resolve_run_spec(
                item,
                variant,
                single_segments=int(args.single_segments),
                dual_segments=int(args.dual_segments),
                nparam_max=nparam_max,
                args=args,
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
                problem_data=problem_data,
                run_spec=run_spec,
                batch_size=int(args.batch_size),
                seed=int(args.seed),
                config_signature=config_signature,
                log_dir=logs_dir,
                show_run_stdout=bool(args.show_run_stdout),
                args=args,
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
