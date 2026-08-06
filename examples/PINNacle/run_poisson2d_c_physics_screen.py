# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Reference-blind strong-plus-Dirichlet screen for Poisson2d-C."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lm-epochs", type=int, default=800)
    parser.add_argument("--energy-points", type=int, default=4096)
    parser.add_argument("--energy-sampler", choices=("random", "sobol"), default="sobol")
    parser.add_argument(
        "--energy-d4",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--checkpoint-points", type=int, default=8192)
    parser.add_argument("--max-residual-mse", type=float)
    parser.add_argument("--confirmation-stream", type=int, default=21_000)
    parser.add_argument(
        "--cone-mode",
        choices=(
            "none",
            "diagnose",
            "harmonic_on_conflict",
            "harmonic_on_violation",
        ),
        default="none",
    )
    parser.add_argument("--cone-near-hole-width", type=float, default=0.1)
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    settings = {
        "PINNACLE_POISSON2D_C_SEED": args.seed,
        "PINNACLE_POISSON2D_C_PLOTS": 0,
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_LM_EPOCHS": args.lm_epochs,
        "PINNACLE_POISSON2D_C_HARD_BC": 1,
        "PINNACLE_POISSON2D_C_UNIFORM_REFRESH": 1,
        "PINNACLE_POISSON2D_C_IMPORTANCE_ADAPTIVE": 0,
        "PINNACLE_POISSON2D_C_RAR": 0,
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT": 1,
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_METRIC": "dirichlet_energy",
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_POINTS": args.checkpoint_points,
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION": int(args.weight > 0.0),
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_WEIGHT": args.weight,
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_POINTS": args.energy_points,
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_D4": int(args.energy_d4),
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_SAMPLER": args.energy_sampler,
        "PINNACLE_POISSON2D_C_CONE_MODE": args.cone_mode,
        "PINNACLE_POISSON2D_C_CONE_NEAR_HOLE_WIDTH": args.cone_near_hole_width,
    }
    if args.max_residual_mse is not None:
        settings["PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_MAX_RESIDUAL_MSE"] = (
            args.max_residual_mse
        )
    for name, value in settings.items():
        os.environ[name] = str(value)


def main() -> int:
    args = parse_args()
    if not math.isfinite(args.weight) or args.weight < 0.0:
        raise ValueError("Dirichlet regularization weight must be finite and nonnegative.")
    if args.lm_epochs <= 0:
        raise ValueError("LM epochs must be positive.")
    if args.energy_points <= 0 or (args.energy_d4 and args.energy_points % 8):
        raise ValueError("Energy points must be positive and divisible by 8 in D4 mode.")
    if args.checkpoint_points <= 0 or args.checkpoint_points % 8:
        raise ValueError("Checkpoint points must be a positive multiple of 8.")
    if args.max_residual_mse is not None and (
        not math.isfinite(args.max_residual_mse)
        or args.max_residual_mse <= 0.0
    ):
        raise ValueError("Maximum residual MSE must be finite and positive.")
    if not math.isfinite(args.cone_near_hole_width) or args.cone_near_hole_width <= 0.0:
        raise ValueError("Cone near-hole width must be finite and positive.")
    if args.cone_mode != "none" and args.weight <= 0.0:
        raise ValueError("The three-objective cone screen requires a positive energy weight.")
    configure_environment(args)

    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(example_dir))

    import poisson2d_c as case

    # The benchmark main program builds its reporting residual cloud before LM,
    # which deliberately consumes the global sampling stream used by the legacy
    # first strong-form cloud.  Reproduce that consumption without loading FEM
    # data so blind screens are trajectory-identical to the reporting pass.
    case.validation_residual_cloud()
    run = case.run_lm_blocks(
        list(case.model.parameters()),
        total_epochs=int(case.LM_EPOCHS),
        adaptive=False,
        importance_adaptive=False,
        uniform_refresh=True,
        dirichlet_regularization=bool(case.DIRICHLET_REGULARIZATION_ENABLED),
        checkpoint_max_residual_mse=args.max_residual_mse,
        checkpoint=True,
        log_prefix=f"{case.CASE_NAME} physics-only",
    )
    tracker = run["tracker"]
    monitor = run["monitor"]
    if tracker is None or monitor is None:
        raise RuntimeError("Physics screening requires a checkpoint tracker and monitor.")

    confirmation_points = case.seeded_d4_domain_points(
        int(args.checkpoint_points),
        stream=int(args.confirmation_stream),
        sampler="sobol",
    )
    confirmation_monitor = case.FixedPhysicsMonitor(
        confirmation_points,
        batch_size=case.RAR_SCORE_BATCH_SIZE,
    )
    terminal_confirmation = confirmation_monitor.evaluate().as_dict()

    tracker.restore(run["optimizer"])
    selected_primary = monitor.evaluate().as_dict()
    selected_confirmation = confirmation_monitor.evaluate().as_dict()
    tolerance = 5e-12 * max(1.0, abs(float(tracker.best_score)))
    if abs(float(selected_primary[tracker.criterion]) - float(tracker.best_score)) > tolerance:
        raise RuntimeError("Restored checkpoint does not reproduce its physics score.")

    payload = {
        "case_name": case.CASE_NAME,
        "seed": int(args.seed),
        "official_reference_loaded": False,
        "config": {
            "lm_epochs": int(case.LM_EPOCHS),
            "uniform_refresh": True,
            "physics_canonical_init": bool(case.PHYSICS_CANONICAL_INIT),
            "dirichlet_regularization_enabled": bool(
                case.DIRICHLET_REGULARIZATION_ENABLED
            ),
            "dirichlet_regularization_weight": float(
                case.DIRICHLET_REGULARIZATION_WEIGHT
            ),
            "dirichlet_regularization_points": int(
                case.DIRICHLET_REGULARIZATION_POINTS
            ),
            "dirichlet_regularization_d4": bool(
                case.DIRICHLET_REGULARIZATION_D4
            ),
            "dirichlet_regularization_sampler": case.DIRICHLET_REGULARIZATION_SAMPLER,
            "primary_monitor_stream": 20_000,
            "confirmation_monitor_stream": int(args.confirmation_stream),
            "monitor_points": int(args.checkpoint_points),
            "max_residual_mse": args.max_residual_mse,
            "cone_mode": case.CONE_AWARE_MODE,
            "cone_near_hole_width": float(case.CONE_NEAR_HOLE_WIDTH),
        },
        "selection": {
            "criterion": tracker.criterion,
            "iteration": int(tracker.best_iteration),
            "block": int(tracker.best_block),
            "label": tracker.best_label,
            "primary": selected_primary,
            "confirmation": selected_confirmation,
            "history": tracker.history,
        },
        "terminal": {
            "iteration": int(run["global_iterations"]),
            "primary": run["terminal_physics"].as_dict(),
            "confirmation": terminal_confirmation,
        },
        "lm_blocks": {
            "blocks": run["blocks"],
            "refinements": run["refinements"],
            "canonical_init": run["canonical_init"],
            "dirichlet_regularization": run["dirichlet_regularization"],
            "cone_aware": run["cone_aware"],
        },
        "wall_s": float(run["wall_s"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"[{case.CASE_NAME}] physics-only weight={args.weight:g} "
        f"cone={args.cone_mode} "
        f"iter={tracker.best_iteration} "
        f"energy={selected_primary['dirichlet_energy']:.9g} "
        f"residual_mse={selected_primary['residual_mse']:.9g}"
    )
    print(f"[{case.CASE_NAME}] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
