# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Matrix-free PCG ablation for the simple AI Feynman fitting example.

This companion to ``fit_ablation.py`` deliberately exercises the PCG path by
forcing ``LM_strategy='matfree'``.  The direct-solve rows in
``fit_ablation.py`` should stay focused on dense LM, linear refinement, and
quadratic extrapolation.  This script instead asks whether matrix-free PCG is
helped by SPLA/Woodbury preconditioning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, os.path.dirname(__file__))

from fit_ablation import setup_optimizer, state_int, to_float

import nestynet

DEFAULT_FILEPATH = "data/pb011_I_12_11_data.csv"
DEFAULT_OUTPUT_DIR = "results/fit_ablation"


@dataclass(frozen=True)
class PCGCase:
    name: str
    spla_enable: bool
    spla_u_source: str
    spla_mode: str = "woodbury"


CASES = (
    PCGCase("matfree_diag_pcg", False, "spla"),
    PCGCase("matfree_spla_hinge", True, "spla"),
    PCGCase("matfree_spla_ritz", True, "ritz_curvature"),
)


def finite_mean(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def finite_max(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return max(clean) if clean else None


def finite_min(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return min(clean) if clean else None


def maybe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def make_cfg(args: argparse.Namespace, case: PCGCase) -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy="matfree",
        spla_enable=case.spla_enable,
        spla_mode=case.spla_mode,
        spla_u_source=case.spla_u_source,
        spla_rank=int(args.spla_rank),
        spla_base_scale=float(args.spla_base_scale),
        spla_ritz_oversample=int(args.spla_ritz_oversample),
        spla_ritz_sweeps=int(args.spla_ritz_sweeps),
        spla_ritz_random_cols=int(args.spla_ritz_random_cols),
        spla_ritz_hinge_cols=int(args.spla_ritz_hinge_cols),
        spla_ritz_recycle=int(args.spla_ritz_recycle),
        spla_flexible=bool(args.spla_flexible),
        spla_rho_thresh=float(args.spla_rho_thresh),
        spla_rho_thresh_rel=float(args.spla_rho_thresh_rel),
        spla_use_highrho_preU=bool(args.spla_use_highrho_pre_u),
        spla_use_highrho_postU=bool(args.spla_use_highrho_post_u),
        max_iter=int(args.epochs) + 1,
        iter_info=None,
        Time_max=None,
        verbose=False,
        log_file=None,
        log_to_console=False,
        val_dataset_check=True,
        linalg_invariant_checks_enable=False,
        colinearity_warning_enable=False,
        auto_enable_linear_refinement=bool(args.linear_refinement),
        linear_refinement=bool(args.linear_refinement),
        use_quadratic_extrapolation=bool(args.quadratic),
        direct_predictor_enable=False,
        local_manifold_enable=False,
        lbfgs_escape_enable=False,
        lbfgs_warm_enable=False,
        use_geodesic_acceleration=False,
        observability_enable=False,
    )


def collect_step_metrics(state: dict[str, Any]) -> dict[str, Any]:
    pcg_info = dict(state.get("pcg_info", {}) or {})
    pcg_its = maybe_int(pcg_info.get("its", state.get("_pcg_last_its", None)))
    return {
        "lm_strategy": state.get("lm_strategy_last", None),
        "pcg_solver": pcg_info.get("solver", None),
        "pcg_its": pcg_its,
        "pcg_relres": to_float(pcg_info.get("relres", state.get("pcg_relres", None))),
        "pcg_rtol": to_float(pcg_info.get("rtol", state.get("pcg_rtol_alg", None))),
        "spla_branch": state.get("spla_branch", None),
        "spla_r_used": state_int(state, "spla_r_used"),
        "spla_rho_hat": to_float(state.get("spla_rho_hat", None)),
        "spla_rho_norm": to_float(state.get("spla_rho_norm", None)),
        "spla_base_eta": to_float(state.get("spla_base_rhs_eta_eff", None)),
        "spla_eta": to_float(state.get("spla_rhs_eta_eff", None)),
        "spla_ritz_dim": state.get("spla_ritz_dim", None),
        "spla_ritz_pos_modes": state.get("spla_ritz_pos_modes", None),
    }


def run_case(args: argparse.Namespace, case: PCGCase) -> tuple[dict[str, Any], dict[str, Any]]:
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
    step_times: list[float] = []
    pcg_its_curve: list[int | None] = []
    pcg_relres_curve: list[float | None] = []
    pcg_solver_curve: list[str | None] = []
    spla_branch_curve: list[str | None] = []
    spla_rank_curve: list[int] = []
    spla_rho_curve: list[float | None] = []
    spla_eta_curve: list[float | None] = []

    train_t0 = time.perf_counter()
    for epoch in range(int(args.epochs)):
        step_t0 = time.perf_counter()
        loss, loss_val = optimizer.step()
        step_times.append(time.perf_counter() - step_t0)

        train_losses.append(to_float(loss))
        validation_losses.append(to_float(loss_val))

        metrics = collect_step_metrics(optimizer.state)
        pcg_its_curve.append(metrics["pcg_its"])
        pcg_relres_curve.append(metrics["pcg_relres"])
        pcg_solver_curve.append(metrics["pcg_solver"])
        spla_branch_curve.append(metrics["spla_branch"])
        spla_rank_curve.append(int(metrics["spla_r_used"] or 0))
        spla_rho_curve.append(metrics["spla_rho_hat"])
        spla_eta_curve.append(metrics["spla_eta"])

        progress_every = int(args.progress_every or 0)
        if progress_every > 0 and ((epoch + 1) % progress_every == 0 or epoch == 0):
            recent = [x for x in pcg_its_curve[-progress_every:] if x is not None and x >= 0]
            recent_mean = (sum(recent) / len(recent)) if recent else float("nan")
            print(
                f"    step={epoch + 1} wall={sum(step_times):.1f}s "
                f"val={validation_losses[-1]:.6g} "
                f"pcg_last={pcg_its_curve[-1]} pcg_recent={recent_mean:.1f} "
                f"solver={pcg_solver_curve[-1]} branch={spla_branch_curve[-1]} "
                f"rank={spla_rank_curve[-1]}",
                flush=True,
            )

        if optimizer.state["halt"]:
            break
    train_wall_s = time.perf_counter() - train_t0

    valid_pcg_its = [its for its in pcg_its_curve if its is not None and its >= 0]
    branch_counts = Counter(branch for branch in spla_branch_curve if branch)
    solver_counts = Counter(solver for solver in pcg_solver_curve if solver)

    result = {
        "case": case.name,
        "mechanisms": asdict(case),
        "config": {
            "LM_strategy": "matfree",
            "linear_refinement": bool(args.linear_refinement),
            "quadratic": bool(args.quadratic),
            "lbfgs_escape_enable": False,
            "lbfgs_warm_enable": False,
            "spla_rank": int(args.spla_rank),
            "spla_base_scale": float(args.spla_base_scale),
            "spla_ritz_oversample": int(args.spla_ritz_oversample),
            "spla_ritz_sweeps": int(args.spla_ritz_sweeps),
            "spla_ritz_random_cols": int(args.spla_ritz_random_cols),
            "spla_ritz_hinge_cols": int(args.spla_ritz_hinge_cols),
            "spla_ritz_recycle": int(args.spla_ritz_recycle),
            "spla_flexible": bool(args.spla_flexible),
            "max_epochs": int(args.epochs),
        },
        "steps_run": int(len(train_losses)),
        "optimizer_iter": state_int(optimizer.state, "iter"),
        "halted": bool(optimizer.state.get("halt", False)),
        "setup_wall_s": float(setup_wall_s),
        "train_wall_s": float(train_wall_s),
        "total_wall_s": float(setup_wall_s + train_wall_s),
        "mean_step_wall_s": finite_mean(step_times),
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_validation_loss": validation_losses[-1] if validation_losses else None,
        "best_train_loss": min((x for x in train_losses if x is not None), default=None),
        "best_validation_loss": min((x for x in validation_losses if x is not None), default=None),
        "accepted_lm_steps": state_int(optimizer.state, "naccept"),
        "accepted_linear_refinements": state_int(optimizer.state, "naccept_lin"),
        "quadratic_accepts": state_int(optimizer.state, "naccept_Quad"),
        "pcg_steps": int(len(valid_pcg_its)),
        "pcg_total_iterations": int(sum(valid_pcg_its)),
        "pcg_mean_iterations": finite_mean([float(x) for x in valid_pcg_its]),
        "pcg_min_iterations": min(valid_pcg_its) if valid_pcg_its else None,
        "pcg_max_iterations": max(valid_pcg_its) if valid_pcg_its else None,
        "pcg_mean_relres": finite_mean(pcg_relres_curve),
        "pcg_max_relres": finite_max(pcg_relres_curve),
        "spla_nonzero_rank_steps": int(sum(1 for rank in spla_rank_curve if rank > 0)),
        "spla_mean_rank": finite_mean([float(rank) for rank in spla_rank_curve]),
        "spla_max_rank": max(spla_rank_curve) if spla_rank_curve else 0,
        "spla_mean_rho_hat": finite_mean(spla_rho_curve),
        "spla_mean_eta": finite_mean(spla_eta_curve),
        "pcg_solver_counts": dict(solver_counts),
        "spla_branch_counts": dict(branch_counts),
        "train_loss_curve": train_losses,
        "validation_loss_curve": validation_losses,
        "step_wall_s_curve": step_times,
        "pcg_its_curve": pcg_its_curve,
        "pcg_relres_curve": pcg_relres_curve,
        "pcg_solver_curve": pcg_solver_curve,
        "spla_branch_curve": spla_branch_curve,
        "spla_rank_curve": spla_rank_curve,
        "spla_rho_curve": spla_rho_curve,
        "spla_eta_curve": spla_eta_curve,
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
        "pcg_mean",
        "pcg_total",
        "spla_rank>0",
        "branches",
    )
    rows = []
    for result in results:
        branches = ",".join(
            f"{key}:{value}"
            for key, value in sorted(result["spla_branch_counts"].items())
        ) or "-"
        rows.append(
            (
                result["case"],
                str(result["steps_run"]),
                f"{result['train_wall_s']:.2f}",
                f"{100.0 * float(result['train_wall_s']) / baseline_wall:.1f}",
                f"{result['final_validation_loss']:.6g}" if result["final_validation_loss"] is not None else "n/a",
                str(result["accepted_linear_refinements"]),
                str(result["quadratic_accepts"]),
                f"{result['pcg_mean_iterations']:.1f}" if result["pcg_mean_iterations"] is not None else "n/a",
                str(result["pcg_total_iterations"]),
                str(result["spla_nonzero_rank_steps"]),
                branches,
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


def default_output_json(filepath: str) -> str:
    stem = Path(filepath).stem
    return str(Path(DEFAULT_OUTPUT_DIR) / f"{stem}_matfree_pcg_ablation.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filepath", default=DEFAULT_FILEPATH)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--ndata-select", type=int, default=2000)
    parser.add_argument("--ndata-select-val", type=int, default=2000)
    parser.add_argument("--num-segments", type=int, default=20)
    parser.add_argument("--linear-refinement", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quadratic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--spla-rank", type=int, default=32)
    parser.add_argument("--spla-base-scale", type=float, default=0.5)
    parser.add_argument("--spla-ritz-oversample", type=int, default=4)
    parser.add_argument("--spla-ritz-sweeps", type=int, default=1)
    parser.add_argument("--spla-ritz-random-cols", type=int, default=4)
    parser.add_argument("--spla-ritz-hinge-cols", type=int, default=0)
    parser.add_argument("--spla-ritz-recycle", type=int, default=8)
    parser.add_argument("--spla-flexible", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--spla-rho-thresh", type=float, default=0.2)
    parser.add_argument("--spla-rho-thresh-rel", type=float, default=0.25)
    parser.add_argument("--spla-use-highrho-pre-u", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--spla-use-highrho-post-u", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--cases",
        default=",".join(case.name for case in CASES),
        help="Comma-separated subset of case names to run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_json is None:
        args.output_json = default_output_json(args.filepath)

    results: list[dict[str, Any]] = []
    metadata: dict[str, Any] | None = None
    suite_t0 = time.perf_counter()
    requested = {name.strip() for name in str(args.cases).split(",") if name.strip()}
    selected_cases = [case for case in CASES if case.name in requested]
    missing = sorted(requested.difference({case.name for case in CASES}))
    if missing:
        raise SystemExit(f"Unknown case name(s): {', '.join(missing)}")
    if not selected_cases:
        raise SystemExit("No cases selected.")

    for case in selected_cases:
        print(f"\nRunning {case.name} ...", flush=True)
        result, metadata = run_case(args, case)
        results.append(result)
        print(
            f"  steps={result['steps_run']} wall={result['train_wall_s']:.2f}s "
            f"val={result['final_validation_loss']:.6g} "
            f"pcg_mean={result['pcg_mean_iterations']:.1f} "
            f"pcg_total={result['pcg_total_iterations']} "
            f"spla_rank>0={result['spla_nonzero_rank_steps']} "
            f"branches={result['spla_branch_counts']}",
            flush=True,
        )

    payload = {
        "metadata": metadata or {},
        "suite": {
            "cases": [case.name for case in selected_cases],
            "suite_wall_s": float(time.perf_counter() - suite_t0),
            "note": "All rows force LM_strategy='matfree'; direct/local dense predictor shortcuts are disabled.",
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
