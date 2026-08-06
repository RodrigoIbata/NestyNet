# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Supervised Poisson2d-C reachability fit with an independent MFS oracle.

The default protocol trains and selects exclusively on independently sampled
MFS-labelled coordinates.  The distributed official reference is loaded only
after the selected checkpoint has been frozen and evaluated on its untouched
MFS test cloud.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

SOTA_L2RE = 0.0094


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--lm-epochs", type=int, default=4000)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--train-points", type=int, default=1248)
    parser.add_argument(
        "--boundary-layer-fraction",
        type=float,
        default=0.0,
        help="Fraction of independent training points placed near hole boundaries.",
    )
    parser.add_argument("--boundary-layer-depth", type=float, default=0.09)
    parser.add_argument(
        "--boundary-training-points",
        type=int,
        default=0,
        help="Additional analytic Dirichlet points, split equally across box and holes.",
    )
    parser.add_argument("--validation-points", type=int, default=8192)
    parser.add_argument("--test-points", type=int, default=16384)
    parser.add_argument("--physics-points", type=int, default=8192)
    parser.add_argument("--checkpoint-output", type=Path)
    parser.add_argument(
        "--training-values",
        choices=("mfs", "official"),
        default="mfs",
    )
    parser.add_argument(
        "--training-coordinates",
        choices=("independent-mfs", "official-mesh"),
        default="independent-mfs",
    )
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    settings = {
        "PINNACLE_POISSON2D_C_SEED": args.seed,
        "PINNACLE_POISSON2D_C_PLOTS": 0,
        "PINNACLE_POISSON2D_C_HARD_BC": 0,
        "PINNACLE_POISSON2D_C_NUM_SEGMENTS": args.segments,
        "PINNACLE_POISSON2D_C_MODEL_SCALE": args.model_scale,
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_CONE_MODE": "none",
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT": 0,
        "PINNACLE_POISSON2D_C_PHYSICS_CANONICAL_INIT": 0,
        "NESTYNET_REFRESH_TRACE": 0,
    }
    for name, value in settings.items():
        os.environ[name] = str(value)


def independent_training_cloud(case, args: argparse.Namespace) -> torch.Tensor:
    layer_count = int(round(args.train_points * args.boundary_layer_fraction / 8.0)) * 8
    layer_count = min(int(args.train_points), max(0, layer_count))
    uniform_count = int(args.train_points) - layer_count
    pieces = []
    if uniform_count:
        pieces.append(
            case.seeded_d4_domain_points(
                uniform_count,
                stream=30_000,
                sampler="sobol",
            )
        )
    if layer_count:
        engine = torch.quasirandom.SobolEngine(
            dimension=2,
            scramble=True,
            seed=int(args.seed) * 1_000_003 + 30_101,
        )
        uv = engine.draw(layer_count // 8).to(dtype=case.dtype)
        angle = 2.0 * math.pi * uv[:, 0]
        # Squaring the radial coordinate resolves the steepest part immediately
        # outside the circular Dirichlet boundary while retaining a finite layer.
        radius = 0.1 + float(args.boundary_layer_depth) * uv[:, 1].square()
        base = torch.column_stack(
            (
                0.3 + radius * torch.cos(angle),
                0.3 + radius * torch.sin(angle),
            )
        ).to(device=case.device, dtype=case.dtype)
        pieces.append(case.d4_orbit(base))
    return torch.cat(pieces, dim=0)


def append_analytic_boundary_training(
    case,
    x_train: torch.Tensor,
    u_train: torch.Tensor,
    count: int,
):
    count = int(count)
    if count == 0:
        return x_train, u_train
    outer_count = count // 2
    inner_count = count - outer_count
    outer, inner = case.phase_shifted_boundary_components(
        outer_count=outer_count,
        inner_count=inner_count,
        phase=0.271,
    )
    boundary = torch.cat((outer, inner), dim=0).to(
        device=case.device, dtype=case.dtype
    )
    target = case.boundary_target(boundary)
    return (
        torch.cat((x_train, boundary), dim=0),
        torch.cat((u_train, target), dim=0),
    )


def main() -> int:
    args = parse_args()
    if args.segments <= 0 or args.lm_epochs <= 0 or args.checkpoint_every <= 0:
        raise ValueError("Segment, LM, and checkpoint counts must be positive.")
    if not 0.0 <= args.boundary_layer_fraction <= 1.0:
        raise ValueError("boundary-layer-fraction must lie in [0, 1].")
    if not 0.0 < args.boundary_layer_depth < 0.1:
        raise ValueError("boundary-layer-depth must lie strictly between 0 and 0.1.")
    if args.boundary_training_points < 0:
        raise ValueError("boundary-training-points must be nonnegative.")
    if args.boundary_training_points and args.boundary_training_points < 8:
        raise ValueError("boundary-training-points must be zero or at least eight.")
    for name in ("train_points", "validation_points", "test_points", "physics_points"):
        value = int(getattr(args, name))
        if value <= 0 or value % 8:
            raise ValueError(f"{name} must be a positive multiple of eight.")
    configure_environment(args)

    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(example_dir))

    import poisson2d_c as case
    import run_poisson2d_c_oracle_capacity as capacity
    from poisson2d_c_oracle import Poisson2DCMFSOracle

    oracle = Poisson2DCMFSOracle()
    boundary_check = oracle.boundary_error(points_per_component=4096)
    if args.training_coordinates == "independent-mfs":
        if args.training_values != "mfs":
            raise ValueError(
                "Independent coordinates can only be labelled by the MFS oracle."
            )
        x_train = independent_training_cloud(case, args)
        u_train = oracle.evaluate(x_train)
        x_train, u_train = append_analytic_boundary_training(
            case, x_train, u_train, args.boundary_training_points
        )
        official_reference_loaded_during_training = False
    else:
        x_train, u_official_early = case.load_reference_cloud(
            device=case.device,
            dtype=case.dtype,
        )
        u_train_oracle = oracle.evaluate(x_train)
        u_train = (
            u_official_early
            if args.training_values == "official"
            else u_train_oracle
        )
        official_reference_loaded_during_training = True
    x_validation = case.seeded_d4_domain_points(
        args.validation_points,
        stream=31_000,
        sampler="sobol",
    )
    x_test = case.seeded_d4_domain_points(
        args.test_points,
        stream=32_000,
        sampler="sobol",
    )
    x_physics = case.seeded_d4_domain_points(
        args.physics_points,
        stream=33_000,
        sampler="sobol",
    )
    u_validation = oracle.evaluate(x_validation)
    u_test = oracle.evaluate(x_test)

    cloud_overlaps = {
        "train_validation": capacity.overlap_count(x_train, x_validation),
        "train_test": capacity.overlap_count(x_train, x_test),
        "validation_test": capacity.overlap_count(x_validation, x_test),
    }
    if any(cloud_overlaps.values()):
        raise RuntimeError(f"Reachability clouds overlap: {cloud_overlaps}")

    canonical = capacity.greedy_initialize(case, x_train, u_train)
    canonical_train = capacity.physical_metrics(case, x_train, u_train)
    canonical_validation = capacity.physical_metrics(
        case,
        x_validation,
        u_validation,
    )
    provider = case.nestynet.adaptors.SegmentedAdaptor(
        case.model,
        segments=torch.arange(case.NUM_SEGMENTS, device=case.device),
    )
    provider.skip_jac_sanity = True
    loader = DataLoader(
        TensorDataset(x_train, u_train),
        batch_size=len(x_train),
        shuffle=False,
    )

    def factory(_optimizer):
        return case.nestynet.optimizer.ResidualsModule(
            [provider],
            loader,
            case.device,
            normalization="mean",
        )

    config = case.nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        force_simultaneous_solution=False,
        max_iter=int(args.lm_epochs),
        chisq_tol=0.0,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        use_quadratic_extrapolation=True,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        spla_enable=False,
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
    )
    optimizer = case.nestynet.optimizer.Predictive_LM_Optimizer(
        list(case.model.parameters()),
        [factory],
        cfg=config,
    )
    best_vector = optimizer.parameter_vector()
    best_validation = canonical_validation
    best_iteration = 0
    first_train_crossing = None
    history = []
    final_loss = None
    started = time.perf_counter()
    for iteration in range(1, int(args.lm_epochs) + 1):
        final_loss, _ = optimizer.step()
        if iteration % int(args.checkpoint_every) == 0 or iteration == args.lm_epochs:
            train = capacity.physical_metrics(case, x_train, u_train)
            validation = capacity.physical_metrics(case, x_validation, u_validation)
            if first_train_crossing is None and train["l2re"] <= SOTA_L2RE:
                first_train_crossing = int(iteration)
            selected = validation["l2re"] < best_validation["l2re"]
            if selected:
                best_validation = validation
                best_vector = optimizer.parameter_vector()
                best_iteration = int(iteration)
            history.append(
                {
                    "iteration": int(iteration),
                    "training_mse": float(final_loss),
                    "train_l2re": train["l2re"],
                    "validation_l2re": validation["l2re"],
                    "selected": bool(selected),
                }
            )
            print(
                f"[supervised capacity] iter={iteration:4d} "
                f"train={train['l2re']:.7g} val={validation['l2re']:.7g}"
            )
        if optimizer.state["halt"]:
            break
    optimizer.load_parameter_vector(best_vector)

    train = capacity.physical_metrics(case, x_train, u_train)
    validation = capacity.physical_metrics(case, x_validation, u_validation)
    test = capacity.physical_metrics(case, x_test, u_test)
    selected_parameter_vector = optimizer.parameter_vector()
    selected_parameter_hash = capacity.tensor_hash(selected_parameter_vector)
    frozen_test_l2re = float(test["l2re"])

    # The official mesh is deliberately revealed only after selection and the
    # untouched MFS test evaluation have both been frozen above.
    x_official, u_official = case.load_reference_cloud(
        device=case.device,
        dtype=case.dtype,
    )
    u_official_oracle = oracle.evaluate(x_official)
    official_mesh = capacity.physical_metrics(case, x_official, u_official)
    official_mesh_oracle = capacity.physical_metrics(
        case, x_official, u_official_oracle
    )
    oracle_official_l2 = capacity.relative_l2(u_official_oracle, u_official)
    physics = capacity.physics_diagnostics(case, x_physics)
    passed_population_target = bool(test["l2re"] <= SOTA_L2RE)
    matched_official_protocol_target = bool(official_mesh["l2re"] <= SOTA_L2RE)
    checkpoint_output = (
        args.output.with_suffix(".pt")
        if args.checkpoint_output is None
        else args.checkpoint_output
    )
    checkpoint_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "parameter_vector": selected_parameter_vector.detach().cpu(),
            "parameter_hash": selected_parameter_hash,
            "restore_contract": (
                "TSOP parameter vector for the recorded NestyNet architecture; "
                "restore through Predictive_LM_Optimizer.load_parameter_vector"
            ),
            "segments": int(args.segments),
            "segment_width": int(case.model.seg_width),
            "model_scale": float(args.model_scale),
            "dtype": str(case.dtype),
            "device_used": str(case.device),
            "boundary_mode": "raw",
        },
        checkpoint_output,
    )
    payload = {
        "case_name": case.CASE_NAME,
        "experiment": (
            "official-value supervised representation-capacity upper bound "
            "with independent MFS validation/test"
            if args.training_values == "official"
            else "independent-MFS-supervised representation reachability"
        ),
        "not_a_pinn_result": True,
        "target_l2re": SOTA_L2RE,
        "passed": passed_population_target,
        "passed_independent_population_target": passed_population_target,
        "matched_official_protocol_target": matched_official_protocol_target,
        "comparison_distribution_changed": True,
        "official_reference_loaded": True,
        "official_reference_loaded_during_training_or_selection": bool(
            official_reference_loaded_during_training
        ),
        "official_reference_revealed_after_frozen_test": bool(
            not official_reference_loaded_during_training
        ),
        "config": {
            "seed": int(args.seed),
            "segments": int(args.segments),
            "segment_width": int(case.model.seg_width),
            "parameter_count": int(sum(p.numel() for p in case.model.parameters())),
            "model_scale": float(args.model_scale),
            "lm_epochs": int(args.lm_epochs),
            "train_points": int(len(x_train)),
            "interior_train_points": int(args.train_points),
            "boundary_training_points": int(args.boundary_training_points),
            "boundary_layer_fraction": float(args.boundary_layer_fraction),
            "boundary_layer_depth": float(args.boundary_layer_depth),
            "checkpoint_every": int(args.checkpoint_every),
            "validation_points": int(args.validation_points),
            "test_points": int(args.test_points),
            "physics_points": int(args.physics_points),
            "dtype": str(case.dtype),
            "device_used": str(case.device),
            "initialization": "supervised greedy, orthogonalize=False",
            "linear_refinement": True,
            "quadratic_extrapolation": True,
            "force_simultaneous_solution": False,
            "training_coordinates": str(args.training_coordinates),
            "training_values": str(args.training_values),
        },
        "oracle": {
            "coefficient_hash": oracle.coefficient_hash,
            "boundary_check": boundary_check,
            "maximum_principle_certificate": oracle.maximum_principle_certificate(
                points_per_component=4096
            ),
            "solve_diagnostics": oracle.solve_diagnostics(),
            "oracle_vs_official_l2re": oracle_official_l2,
        },
        "clouds": {
            "train_hash": capacity.tensor_hash(x_train, u_train),
            "validation_hash": capacity.tensor_hash(x_validation, u_validation),
            "test_hash": capacity.tensor_hash(x_test, u_test),
            **cloud_overlaps,
        },
        "canonical": {
            **canonical,
            "train": canonical_train,
            "validation": canonical_validation,
        },
        "optimization": {
            "completed_iterations": int(iteration),
            "selected_iteration": int(best_iteration),
            "first_train_crossing_iteration": first_train_crossing,
            "final_loss": float(final_loss),
            "wall_s": time.perf_counter() - started,
            "history": history,
        },
        "selected": {
            "train_oracle": train,
            "validation_oracle": validation,
            "test_oracle": test,
            "frozen_test_l2re_before_official_reveal": frozen_test_l2re,
            "official_mesh": official_mesh,
            "official_mesh_oracle_target": official_mesh_oracle,
            "parameter_hash": selected_parameter_hash,
        },
        "checkpoint": {
            "path": str(checkpoint_output),
            "parameter_hash": selected_parameter_hash,
            "restore_contract": "optimizer TSOP parameter vector",
        },
        "physics_diagnostics": physics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        f"[{case.CASE_NAME}] train={train['l2re']:.9g} "
        f"test={test['l2re']:.9g} "
        f"official={official_mesh['l2re']:.9g} "
        f"population_pass={passed_population_target} "
        f"official_match={matched_official_protocol_target}"
    )
    print(f"[{case.CASE_NAME}] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
