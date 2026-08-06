# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Predictive-mechanism ablation for the simple AI Feynman fitting example.

This is intentionally close to ``fit_simple.py``: it uses the same
segmented NestyNet model and direct-solve LM path, but runs a deterministic
cumulative ablation over the three predictor mechanisms discussed in the
paper:

    baseline LM -> + linear refinement -> + quadratic extrapolation
    -> + direct predictor -> + local-manifold subspace solve.

L-BFGS rescue is disabled in every row so it cannot hide the contribution of
the predictive mechanisms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

DEFAULT_FILEPATH = "data/pb029_I_30_3_data.csv"
DEFAULT_OUTPUT_DIR = "results/fit_ablation"

MODEL_BASE_NAME = "G_Model"
GMODEL_SCALE = 0.1
BLOCK_SIZE_TARGET = None


@dataclass(frozen=True)
class AblationCase:
    name: str
    linear_refinement: bool
    quadratic: bool
    direct_predictor: bool
    local_manifold: bool


CASES = (
    AblationCase("baseline_lm", False, False, False, False),
    AblationCase("plus_linear_refinement", True, False, False, False),
    AblationCase("plus_quadratic", True, True, False, False),
    AblationCase("plus_direct_predictor", True, True, True, False),
    AblationCase("all_predictors", True, True, True, True),
)


def optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    if value.lower() in {"none", "off", "false", "no"}:
        return None
    return float(value)


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def setup_optimizer(
    *,
    cfg: nestynet.optimizer.LMConfig,
    filepath: str,
    batch_size: int,
    ndata_select: int,
    ndata_select_val: int,
    num_segments: int,
    seed: int,
) -> tuple[nestynet.optimizer.Predictive_LM_Optimizer, dict[str, Any]]:
    initialize_environment(seed=seed)

    _x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    nyvars = y_data.shape[1]
    nout_size = nyvars

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        nout_size,
        nxvars,
        num_segments,
        GMODEL_SCALE,
        dtype,
        device,
    ).to(device).to(dtype)

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    datagen_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    datagen_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    params = list(model.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(num_segments),
                block_size_target=BLOCK_SIZE_TARGET,
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )

        return factory

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [seg_factory(datagen_train)],
        residual_module_factories_val=[seg_factory(datagen_val)],
        cfg=cfg,
    )

    metadata = {
        "filepath": filepath,
        "nxvars": int(nxvars),
        "nyvars": int(nyvars),
        "num_segments": int(num_segments),
        "parameter_count": int(sum(param.numel() for param in params)),
        "device": str(device),
        "dtype": str(dtype),
        "train_size": int(len(dataset_train)),
        "validation_size": int(len(dataset_val)),
        "batch_size": int(batch_size),
        "seed": int(seed),
    }
    return lm_optimizer, metadata


def make_cfg(args: argparse.Namespace, case: AblationCase) -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=int(args.epochs) + 1,
        iter_info=None,
        Time_max=None,
        verbose=False,
        log_file=None,
        log_to_console=False,
        val_dataset_check=True,
        linalg_invariant_checks_enable=False,
        colinearity_warning_enable=False,
        auto_enable_linear_refinement=case.linear_refinement,
        linear_refinement=case.linear_refinement,
        use_quadratic_extrapolation=case.quadratic,
        direct_predictor_enable=case.direct_predictor,
        direct_predictor_use_U=args.direct_use_u,
        direct_predictor_u_source=args.direct_u_source,
        direct_predictor_rank=args.direct_rank,
        local_manifold_enable=case.local_manifold,
        local_manifold_warmup_iters=args.local_warmup_iters,
        lm_subspace_rank=args.local_rank,
        lm_subspace_use_U=args.local_use_u,
        lbfgs_escape_enable=False,
        lbfgs_warm_enable=False,
        use_geodesic_acceleration=False,
        observability_enable=False,
    )


def metric_for_target(train_loss: float | None, val_loss: float | None, metric: str) -> float | None:
    if metric == "train":
        return train_loss
    if metric == "validation":
        return val_loss if val_loss is not None else train_loss
    raise ValueError(f"Unknown target metric: {metric}")


def state_int(state: dict[str, Any], key: str) -> int:
    value = state.get(key, 0)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def run_case(args: argparse.Namespace, case: AblationCase) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = make_cfg(args, case)
    setup_t0 = time.perf_counter()
    optimizer, metadata = setup_optimizer(
        cfg=cfg,
        filepath=args.filepath,
        batch_size=args.batch_size,
        ndata_select=args.ndata_select,
        ndata_select_val=args.ndata_select_val,
        num_segments=args.num_segments,
        seed=args.seed,
    )
    setup_wall_s = time.perf_counter() - setup_t0

    train_losses: list[float | None] = []
    validation_losses: list[float | None] = []
    reached_target = False
    target_loss = optional_float(args.target_loss)

    train_t0 = time.perf_counter()
    for _epoch in range(int(args.epochs)):
        loss, loss_val = optimizer.step()
        train_loss = to_float(loss)
        val_loss = to_float(loss_val)
        train_losses.append(train_loss)
        validation_losses.append(val_loss)

        target_metric = metric_for_target(train_loss, val_loss, args.target_metric)
        if target_loss is not None and target_metric is not None and target_metric <= target_loss:
            reached_target = True
            break
        if optimizer.state["halt"]:
            break
    train_wall_s = time.perf_counter() - train_t0

    state = optimizer.state
    result = {
        "case": case.name,
        "mechanisms": asdict(case),
        "config": {
            "direct_predictor_use_U": args.direct_use_u,
            "direct_predictor_u_source": args.direct_u_source,
            "direct_predictor_rank": int(args.direct_rank),
            "local_manifold_warmup_iters": int(args.local_warmup_iters),
            "lm_subspace_rank": int(args.local_rank),
            "lm_subspace_use_U": args.local_use_u,
            "linear_refinement": bool(case.linear_refinement),
            "lbfgs_escape_enable": False,
            "lbfgs_warm_enable": False,
            "target_loss": target_loss,
            "target_metric": args.target_metric,
            "max_epochs": int(args.epochs),
        },
        "steps_run": int(len(train_losses)),
        "optimizer_iter": state_int(state, "iter"),
        "halted": bool(state.get("halt", False)),
        "reached_target": bool(reached_target),
        "setup_wall_s": float(setup_wall_s),
        "train_wall_s": float(train_wall_s),
        "total_wall_s": float(setup_wall_s + train_wall_s),
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_validation_loss": validation_losses[-1] if validation_losses else None,
        "best_train_loss": min((x for x in train_losses if x is not None), default=None),
        "best_validation_loss": min((x for x in validation_losses if x is not None), default=None),
        "accepted_lm_steps": state_int(state, "naccept"),
        "accepted_linear_refinements": state_int(state, "naccept_lin"),
        "quadratic_accepts": state_int(state, "naccept_Quad"),
        "quadratic_skipped_total": state_int(state, "total_skipped_Quad"),
        "direct_attempts": state_int(state, "direct_predictor_attempts"),
        "direct_successes": state_int(state, "direct_predictor_success"),
        "local_attempts": state_int(state, "lm_subspace_attempts"),
        "local_successes": state_int(state, "lm_subspace_success"),
        "lbfgs_accepts": state_int(state, "naccept_lbfgs"),
        "last_lm_strategy": state.get("lm_strategy_last", None),
        "train_loss_curve": train_losses,
        "validation_loss_curve": validation_losses,
    }
    return result, metadata


def print_summary(results: list[dict[str, Any]]) -> None:
    baseline = results[0]
    baseline_wall = max(float(baseline["train_wall_s"]), 1e-12)

    header = (
        "case",
        "steps",
        "wall_s",
        "wall_%",
        "val_loss",
        "linref",
        "quad",
        "direct",
        "local",
    )
    rows = []
    for result in results:
        rows.append(
            (
                result["case"],
                str(result["steps_run"]),
                f"{result['train_wall_s']:.2f}",
                f"{100.0 * float(result['train_wall_s']) / baseline_wall:.1f}",
                f"{result['final_validation_loss']:.6g}" if result["final_validation_loss"] is not None else "n/a",
                str(result["accepted_linear_refinements"]),
                str(result["quadratic_accepts"]),
                f"{result['direct_successes']}/{result['direct_attempts']}",
                f"{result['local_successes']}/{result['local_attempts']}",
            )
        )

    widths = [
        max(len(str(row[index])) for row in (header, *rows))
        for index in range(len(header))
    ]
    print("  ".join(str(header[index]).ljust(widths[index]) for index in range(len(header))))
    print("  ".join("-" * widths[index] for index in range(len(header))))
    for row in rows:
        print("  ".join(str(row[index]).ljust(widths[index]) for index in range(len(row))))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filepath", default=DEFAULT_FILEPATH)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--target-loss", default="1e-8", help="Use 'none' to disable target-based early stopping.")
    parser.add_argument("--target-metric", choices=("validation", "train"), default="validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--ndata-select", type=int, default=2000)
    parser.add_argument("--ndata-select-val", type=int, default=2000)
    parser.add_argument("--num-segments", type=int, default=20)
    parser.add_argument("--direct-use-u", choices=("never", "cached", "auto"), default="never")
    parser.add_argument(
        "--direct-u-source",
        choices=("spla", "ritz_curvature", "dense_curvature"),
        default="spla",
    )
    parser.add_argument("--direct-rank", type=int, default=12)
    parser.add_argument("--local-use-u", choices=("never", "cached", "auto"), default="cached")
    parser.add_argument("--local-rank", type=int, default=16)
    parser.add_argument("--local-warmup-iters", type=int, default=100)
    return parser.parse_args()


def default_output_json(filepath: str) -> str:
    stem = Path(filepath).stem
    return str(Path(DEFAULT_OUTPUT_DIR) / f"{stem}_predictive_mechanisms.json")


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = default_output_json(args.filepath)
    results: list[dict[str, Any]] = []
    metadata: dict[str, Any] | None = None
    suite_t0 = time.perf_counter()

    for case in CASES:
        print(f"\nRunning {case.name} ...", flush=True)
        result, metadata = run_case(args, case)
        results.append(result)
        print(
            f"  steps={result['steps_run']} wall={result['train_wall_s']:.2f}s "
            f"val={result['final_validation_loss']:.6g} "
            f"quad={result['quadratic_accepts']} "
            f"direct={result['direct_successes']}/{result['direct_attempts']} "
            f"local={result['local_successes']}/{result['local_attempts']}",
            flush=True,
        )

    payload = {
        "metadata": metadata or {},
        "suite": {
            "cases": [case.name for case in CASES],
            "suite_wall_s": float(time.perf_counter() - suite_t0),
            "note": "L-BFGS rescue is disabled in every case.",
        },
        "results": results,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nSummary:")
    print_summary(results)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
