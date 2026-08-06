# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Reference-blind soft Poisson2d-C PDE/outer/inner cone screen."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

GATE_RELATIVE_IMPROVEMENT = 0.02
GATE_TASK_REGRESSION_LIMIT = 0.10
TASK_KEYS = ("pde_mse", "outer_boundary_mse", "inner_boundary_mse")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cone-mode",
        choices=("diagnose", "harmonic_on_violation"),
        required=True,
    )
    parser.add_argument(
        "--sampling-mode",
        choices=("paper_csg", "balanced"),
        default="paper_csg",
    )
    parser.add_argument("--lm-epochs", type=int, default=800)
    parser.add_argument("--domain-points", type=int, default=8192)
    parser.add_argument("--boundary-points", type=int, default=2048)
    parser.add_argument("--monitor-domain-points", type=int, default=8192)
    parser.add_argument("--monitor-boundary-points", type=int, default=2048)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--cone-feasibility-tol", type=float, default=1.0e-10)
    parser.add_argument(
        "--canonical-init",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--paired-control", type=Path)
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    settings = {
        "PINNACLE_POISSON2D_C_SEED": args.seed,
        "PINNACLE_POISSON2D_C_PLOTS": 0,
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_HARD_BC": 0,
        "PINNACLE_POISSON2D_C_STATIC_POINTS": 1,
        "PINNACLE_POISSON2D_C_NUM_SEGMENTS": args.segments,
        "PINNACLE_POISSON2D_C_MODEL_SCALE": args.model_scale,
        "PINNACLE_POISSON2D_C_COLL": args.domain_points + args.boundary_points,
        "PINNACLE_POISSON2D_C_N_BC": args.boundary_points,
        "PINNACLE_POISSON2D_C_LM_EPOCHS": args.lm_epochs,
        "PINNACLE_POISSON2D_C_UNIFORM_REFRESH": 0,
        "PINNACLE_POISSON2D_C_IMPORTANCE_ADAPTIVE": 0,
        "PINNACLE_POISSON2D_C_RAR": 0,
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION": 0,
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT": 0,
        "PINNACLE_POISSON2D_C_PHYSICS_CANONICAL_INIT": 0,
        "PINNACLE_POISSON2D_C_CONE_MODE": args.cone_mode,
        "PINNACLE_POISSON2D_C_CONE_FEASIBILITY_TOL": args.cone_feasibility_tol,
        "PINNACLE_POISSON2D_C_CONE_DIAGNOSTIC_EVERY": 1,
    }
    for name, value in settings.items():
        os.environ[name] = str(value)


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "lm_epochs": args.lm_epochs,
        "domain_points": args.domain_points,
        "boundary_points": args.boundary_points,
        "monitor_domain_points": args.monitor_domain_points,
        "monitor_boundary_points": args.monitor_boundary_points,
        "checkpoint_every": args.checkpoint_every,
        "segments": args.segments,
    }
    bad = [name for name, value in positive.items() if int(value) <= 0]
    if bad:
        raise ValueError("Soft screen positive-count check failed for " + ", ".join(bad))
    if args.monitor_domain_points % 8:
        raise ValueError("Monitor domain points must be divisible by 8 for D4 closure.")
    if args.boundary_points < 8 or args.monitor_boundary_points < 8:
        raise ValueError("Boundary clouds need at least one point per geometric component.")
    if not math.isfinite(args.model_scale) or args.model_scale <= 0.0:
        raise ValueError("Model scale must be finite and positive.")
    if (
        not math.isfinite(args.cone_feasibility_tol)
        or args.cone_feasibility_tol <= 0.0
    ):
        raise ValueError("Cone feasibility tolerance must be finite and positive.")
    if args.cone_mode == "diagnose" and args.paired_control is not None:
        raise ValueError("The diagnostic control does not consume a paired-control file.")
    if args.cone_mode == "harmonic_on_violation" and args.paired_control is None:
        raise ValueError("The active branch requires --paired-control from diagnose mode.")


def _paired_config(payload: dict) -> dict:
    ignored = {"cone_mode"}
    return {
        key: value
        for key, value in payload["config"].items()
        if key not in ignored
    }


def evaluate_gate(active: dict, control: dict) -> dict:
    if active.get("official_reference_loaded") is not False:
        raise ValueError("Active result is not reference-blind.")
    if control.get("official_reference_loaded") is not False:
        raise ValueError("Paired control is not reference-blind.")
    if control.get("config", {}).get("cone_mode") != "diagnose":
        raise ValueError("Paired control must use cone-mode diagnose.")
    if active["seed"] != control.get("seed"):
        raise ValueError("Paired branches have different seeds.")
    if _paired_config(active) != _paired_config(control):
        raise ValueError("Paired soft-screen configurations differ.")
    if active.get("cone", {}).get("feasibility_tol") != control.get("cone", {}).get(
        "feasibility_tol"
    ):
        raise ValueError("Paired soft-screen cone feasibility tolerances differ.")

    hash_keys = (
        "initial_parameter_hash",
        "post_canonical_parameter_hash",
        "training_cloud_hash_bundle",
        "primary_monitor_hash_bundle",
        "confirmation_monitor_hash_bundle",
    )
    hash_checks = {
        key: active["provenance"][key] == control["provenance"].get(key)
        for key in hash_keys
    }
    if not all(hash_checks.values()):
        raise ValueError("Paired soft-screen initialization or point hashes differ.")

    active_primary = active["selection"]["primary"]
    active_confirmation = active["selection"]["confirmation"]
    control_primary = control["selection"]["primary"]
    control_confirmation = control["selection"]["confirmation"]
    improvement_factor = 1.0 - GATE_RELATIVE_IMPROVEMENT
    regression_factor = 1.0 + GATE_TASK_REGRESSION_LIMIT
    primary_improved = (
        active_primary["soft_task_sum"]
        <= improvement_factor * control_primary["soft_task_sum"]
    )
    confirmation_improved = (
        active_confirmation["soft_task_sum"]
        <= improvement_factor * control_confirmation["soft_task_sum"]
    )
    task_guards = {
        f"primary_{key}": active_primary[key] <= regression_factor * control_primary[key]
        for key in TASK_KEYS
    }
    task_guards.update(
        {
            f"confirmation_{key}": active_confirmation[key]
            <= regression_factor * control_confirmation[key]
            for key in TASK_KEYS
        }
    )
    conditions = {
        "paired_hashes_match": all(hash_checks.values()),
        "active_completed_requested_budget": (
            active["optimizer"]["completed_iterations"]
            == active["optimizer"]["requested_iterations"]
            and active["optimizer"]["requested_iterations"] > 0
        ),
        "control_completed_requested_budget": (
            control.get("optimizer", {}).get("completed_iterations", -1)
            == control.get("optimizer", {}).get("requested_iterations", -2)
            and control.get("optimizer", {}).get("requested_iterations", -2) > 0
        ),
        "intervention_occurred": active["cone"]["interventions_total"] > 0,
        "primary_sum_improved_by_2pct": bool(primary_improved),
        "confirmation_sum_improved_by_2pct": bool(confirmation_improved),
        **{f"task_guard_{key}": bool(value) for key, value in task_guards.items()},
    }
    return {
        "evaluated": True,
        "reference_blind": True,
        "relative_improvement_required": GATE_RELATIVE_IMPROVEMENT,
        "individual_task_regression_limit": GATE_TASK_REGRESSION_LIMIT,
        "conditions": conditions,
        "passed": all(conditions.values()),
        "control_output": str(active["gate"]["control_output"]),
    }


def main() -> int:
    args = parse_args()
    _validate_args(args)
    configure_environment(args)

    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(example_dir))

    import poisson2d_c as case

    if args.sampling_mode == "paper_csg":
        clouds = case.paper_csg_training_clouds(
            seed=args.seed,
            domain_count=args.domain_points,
            boundary_count=args.boundary_points,
        )
    else:
        clouds = case.balanced_soft_training_clouds(
            domain_count=args.domain_points,
            boundary_count=args.boundary_points,
        )

    monitor_outer = args.monitor_boundary_points // 2
    monitor_inner = args.monitor_boundary_points - monitor_outer
    primary_outer, primary_inner = case.phase_shifted_boundary_components(
        outer_count=monitor_outer,
        inner_count=monitor_inner,
        phase=0.5,
    )
    confirmation_outer, confirmation_inner = case.phase_shifted_boundary_components(
        outer_count=monitor_outer,
        inner_count=monitor_inner,
        phase=0.25,
    )
    primary_monitor = case.FixedSoftPhysicsMonitor(
        case.seeded_d4_domain_points(
            args.monitor_domain_points,
            stream=20_000,
            sampler="sobol",
        ),
        primary_outer,
        primary_inner,
        batch_size=case.RAR_SCORE_BATCH_SIZE,
    )
    confirmation_monitor = case.FixedSoftPhysicsMonitor(
        case.seeded_d4_domain_points(
            args.monitor_domain_points,
            stream=21_000,
            sampler="sobol",
        ),
        confirmation_outer,
        confirmation_inner,
        batch_size=case.RAR_SCORE_BATCH_SIZE,
    )

    run = case.run_soft_three_objective_lm(
        list(case.model.parameters()),
        clouds=clouds,
        monitor=primary_monitor,
        total_epochs=args.lm_epochs,
        checkpoint_every=args.checkpoint_every,
        cone_mode=args.cone_mode,
        canonical_init=bool(args.canonical_init),
        log_prefix=f"{case.CASE_NAME} soft {args.cone_mode}",
    )
    terminal_confirmation = confirmation_monitor.evaluate().as_dict()
    tracker = run["tracker"]
    tracker.restore(run["optimizer"])
    selected_primary = primary_monitor.evaluate().as_dict()
    selected_confirmation = confirmation_monitor.evaluate().as_dict()
    tolerance = 5e-12 * max(1.0, abs(float(tracker.best_score)))
    if abs(selected_primary[tracker.criterion] - float(tracker.best_score)) > tolerance:
        raise RuntimeError("Restored soft checkpoint does not reproduce its score.")

    training_metadata = dict(clouds["metadata"])
    provenance = {
        "initial_parameter_hash": run["initial_parameter_hash"],
        "post_canonical_parameter_hash": run["post_canonical_parameter_hash"],
        "selected_parameter_hash": case._tensor_bundle_hash(
            run["optimizer"].parameter_vector()
        ),
        "terminal_parameter_hash": run["terminal_parameter_hash"],
        "training_cloud_hash_bundle": case._tensor_bundle_hash(
            clouds["pde_points"],
            clouds["packed_boundary_points"],
        ),
        "primary_monitor_hash_bundle": case._tensor_bundle_hash(
            primary_monitor.domain_points,
            primary_monitor.outer_points,
            primary_monitor.inner_points,
        ),
        "confirmation_monitor_hash_bundle": case._tensor_bundle_hash(
            confirmation_monitor.domain_points,
            confirmation_monitor.outer_points,
            confirmation_monitor.inner_points,
        ),
    }
    payload = {
        "case_name": case.CASE_NAME,
        "seed": int(args.seed),
        "official_reference_loaded": False,
        "method_identity": (
            "NestyNet direct-LM analogue of the published three-task geometry; "
            "not the unreleased H-ConFIG hybrid"
        ),
        "config": {
            "cone_mode": args.cone_mode,
            "sampling_mode": args.sampling_mode,
            "lm_epochs": int(args.lm_epochs),
            "domain_points": int(args.domain_points),
            "boundary_points": int(args.boundary_points),
            "monitor_domain_points": int(args.monitor_domain_points),
            "monitor_boundary_points": int(args.monitor_boundary_points),
            "checkpoint_every": int(args.checkpoint_every),
            "segments": int(args.segments),
            "model_scale": float(args.model_scale),
            "cone_feasibility_tol": float(args.cone_feasibility_tol),
            "canonical_init": bool(args.canonical_init),
            "dtype": str(case.dtype),
            "objective_labels": ["pde", "outer_boundary", "inner_boundary"],
            "objective_weights": [1.0, 1.0, 1.0],
            "objective_normalizations": ["mean", "mean", "mean"],
            "pde_includes_boundary_rows": True,
        },
        "training_cloud": training_metadata,
        "provenance": provenance,
        "canonical_init": run["canonical_init"],
        "selection": {
            "criterion": tracker.criterion,
            "iteration": int(tracker.best_iteration),
            "label": tracker.best_label,
            "primary": selected_primary,
            "confirmation": selected_confirmation,
            "history": tracker.history,
        },
        "terminal": {
            "iteration": int(run["completed_iterations"]),
            "primary": run["terminal_physics"].as_dict(),
            "confirmation": terminal_confirmation,
        },
        "training_objectives": {
            "start": run["objective_components_start"],
            "final": run["objective_components_final"],
        },
        "optimizer": {
            "requested_iterations": int(run["requested_iterations"]),
            "completed_iterations": int(run["completed_iterations"]),
            "halted": bool(run["halted"]),
            "final_loss": run["final_loss"],
        },
        "cone": run["cone"],
        "monitors": {
            "primary_hashes": primary_monitor.hashes,
            "confirmation_hashes": confirmation_monitor.hashes,
        },
        "gate": {
            "evaluated": False,
            "control_output": (
                None if args.paired_control is None else str(args.paired_control)
            ),
            "relative_improvement_required": GATE_RELATIVE_IMPROVEMENT,
            "individual_task_regression_limit": GATE_TASK_REGRESSION_LIMIT,
            "cross_seed_rule": (
                "advance only after the seed-42 paired physics gate passes"
            ),
            "fem_rule": (
                "load FEM only after confirmation-mean improvement >=5%, "
                "wins on >=2/3 seeds, and no seed/task regression >10%"
            ),
        },
        "wall_s": float(run["wall_s"]),
    }
    if args.paired_control is not None:
        control = json.loads(args.paired_control.read_text())
        payload["gate"] = evaluate_gate(payload, control)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        f"[{case.CASE_NAME}] soft cone={args.cone_mode} "
        f"iter={tracker.best_iteration} "
        f"primary={selected_primary['soft_task_sum']:.9g} "
        f"confirmation={selected_confirmation['soft_task_sum']:.9g}"
    )
    if payload["gate"]["evaluated"]:
        print(f"[{case.CASE_NAME}] seed-{args.seed} gate={payload['gate']['passed']}")
    print(f"[{case.CASE_NAME}] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
