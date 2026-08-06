# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Oracle-supervised capacity test for the 24-segment Poisson2d-C model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

SOTA_L2RE = 0.0094


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument(
        "--boundary-mode",
        choices=("hard", "raw"),
        default="hard",
    )
    parser.add_argument(
        "--initialization",
        choices=("amplitude", "greedy"),
        default="amplitude",
    )
    parser.add_argument("--train-points", type=int, default=16384)
    parser.add_argument("--validation-points", type=int, default=8192)
    parser.add_argument("--test-points", type=int, default=16384)
    parser.add_argument("--physics-points", type=int, default=8192)
    parser.add_argument("--adam-steps", type=int, default=10000)
    parser.add_argument("--adam-batch-size", type=int, default=2048)
    parser.add_argument("--adam-lr", type=float, default=1.0e-3)
    parser.add_argument("--adam-min-lr", type=float, default=1.0e-5)
    parser.add_argument("--adam-checkpoint-every", type=int, default=100)
    parser.add_argument("--lm-epochs", type=int, default=500)
    parser.add_argument("--lm-checkpoint-every", type=int, default=25)
    parser.add_argument("--canonical-rcond", type=float, default=1.0e-2)
    parser.add_argument(
        "--linear-refinement",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--quadratic-extrapolation",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--reveal-reference-on-pass",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive = (
        "segments",
        "train_points",
        "validation_points",
        "test_points",
        "physics_points",
        "adam_batch_size",
        "adam_checkpoint_every",
        "lm_checkpoint_every",
    )
    bad = [name for name in positive if int(getattr(args, name)) <= 0]
    if bad:
        raise ValueError("Positive-count check failed for " + ", ".join(bad))
    for name in ("train_points", "validation_points", "test_points", "physics_points"):
        if int(getattr(args, name)) % 8:
            raise ValueError(f"{name} must be divisible by eight for D4 closure.")
    if args.adam_steps < 0 or args.lm_epochs < 0:
        raise ValueError("Optimizer step counts must be nonnegative.")
    finite_positive = (
        "model_scale",
        "adam_lr",
        "adam_min_lr",
        "canonical_rcond",
    )
    for name in finite_positive:
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if args.adam_min_lr > args.adam_lr:
        raise ValueError("adam_min_lr cannot exceed adam_lr.")


def configure_environment(args: argparse.Namespace) -> None:
    settings = {
        "PINNACLE_POISSON2D_C_SEED": args.seed,
        "PINNACLE_POISSON2D_C_PLOTS": 0,
        "PINNACLE_POISSON2D_C_HARD_BC": int(args.boundary_mode == "hard"),
        "PINNACLE_POISSON2D_C_HARD_BC_ZERO_CORRECTION_INIT": 1,
        "PINNACLE_POISSON2D_C_NUM_SEGMENTS": args.segments,
        "PINNACLE_POISSON2D_C_MODEL_SCALE": args.model_scale,
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_UNIFORM_REFRESH": 0,
        "PINNACLE_POISSON2D_C_IMPORTANCE_ADAPTIVE": 0,
        "PINNACLE_POISSON2D_C_RAR": 0,
        "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION": 0,
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT": 0,
        "PINNACLE_POISSON2D_C_PHYSICS_CANONICAL_INIT": 0,
        "PINNACLE_POISSON2D_C_CONE_MODE": "none",
        "NESTYNET_REFRESH_TRACE": 0,
    }
    for name, value in settings.items():
        os.environ[name] = str(value)


def tensor_hash(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()[:16]


def overlap_count(left: torch.Tensor, right: torch.Tensor) -> int:
    left_rows = {tuple(row) for row in left.detach().cpu().tolist()}
    right_rows = {tuple(row) for row in right.detach().cpu().tolist()}
    return len(left_rows.intersection(right_rows))


def relative_l2(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(
        torch.linalg.vector_norm((prediction - target).reshape(-1))
        / torch.linalg.vector_norm(target.reshape(-1)).clamp_min(1.0e-30)
    )


def physical_prediction(case, points: torch.Tensor, *, batch_size: int = 4096) -> torch.Tensor:
    pieces = []
    with torch.no_grad():
        for chunk in points.split(max(1, int(batch_size))):
            raw = case.seg_adapt.forward(chunk)
            pieces.append(case.transformed_solution(chunk, raw))
    return torch.cat(pieces, dim=0)


def physical_metrics(case, points: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    prediction = physical_prediction(case, points)
    error = prediction - target
    return {
        "l2re": relative_l2(prediction, target),
        "rmse": float(error.square().mean().sqrt()),
        "max_abs": float(error.abs().max()),
    }


def lift_values(case, points: torch.Tensor) -> dict[str, torch.Tensor]:
    if case.USE_HARD_BC:
        return case.hard_bc_lifting_values(points)
    shape = (points.size(0), 1)
    return {
        "g": torch.zeros(shape, device=points.device, dtype=points.dtype),
        "phi": torch.ones(shape, device=points.device, dtype=points.dtype),
    }


def amplitude_only_initialize(case, x_train, u_train, *, rcond: float) -> dict[str, object]:
    base = case.seg_adapt.base_model
    with torch.no_grad():
        base.a_fit.zero_()
        geometry = lift_values(case, x_train)
        zero = torch.zeros_like(u_train)
        cache = case.seg_adapt.build_cache((x_train, zero))
        soft = cache["soft"][:, 0, :, :]
        batch, width, segments = soft.shape
        features = geometry["phi"] * soft.reshape(batch, width * segments)
        rhs = u_train - geometry["g"]
        solution = torch.linalg.lstsq(
            features,
            rhs,
            rcond=float(rcond),
        ).solution[:, 0]
        # Cache columns are W-major/S-minor; a_fit storage is S-major/W-minor.
        storage_solution = solution.reshape(width, segments).transpose(0, 1).reshape(-1)
        base.a_fit.copy_(storage_solution)
        prediction = geometry["g"] + geometry["phi"] * case.seg_adapt.forward(x_train)
        residual = prediction - u_train
        reconstruction = features @ solution.unsqueeze(1) + geometry["g"]
        mapping_error = float((reconstruction - prediction).abs().max())
        if mapping_error > 1.0e-10:
            raise RuntimeError(
                f"Amplitude feature/storage mapping mismatch: {mapping_error:.3e}."
            )
    return {
        "rcond": float(rcond),
        "amplitude_count": int(solution.numel()),
        "amplitude_norm": float(solution.norm()),
        "train_l2re": relative_l2(prediction, u_train),
        "train_rmse": float(residual.square().mean().sqrt()),
        "mapping_max_abs": mapping_error,
    }


def greedy_initialize(case, x_train, u_train) -> dict[str, object]:
    started = time.perf_counter()
    info = case.seg_adapt.base_model.canonical_init_greedy(
        x_train,
        u_train,
        segments=list(range(int(case.NUM_SEGMENTS))),
        affine_first=True,
        ridge=1.0e-6,
        bias_mode="quantile",
        orthogonalize=False,
        update_seed=True,
        collect_metrics=True,
    )
    metrics = info.get("_canonical_metrics", {})
    selected = physical_metrics(case, x_train, u_train)
    return {
        "kind": "supervised_greedy",
        "orthogonalize": False,
        "train_l2re": selected["l2re"],
        "train_rmse": selected["rmse"],
        "objective_pre": float(metrics.get("objective_pre", float("nan"))),
        "objective_post": float(metrics.get("objective_post", float("nan"))),
        "wall_s": time.perf_counter() - started,
    }


def parameter_vector(parameters) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(list(parameters)).detach().clone()


def restore_parameter_vector(parameters, vector: torch.Tensor) -> None:
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(vector, list(parameters))


def run_adam(
    case,
    *,
    x_train,
    u_train,
    x_validation,
    u_validation,
    steps: int,
    batch_size: int,
    learning_rate: float,
    minimum_learning_rate: float,
    checkpoint_every: int,
    seed: int,
) -> dict[str, object]:
    parameters = list(case.model.parameters())
    best_vector = parameter_vector(parameters)
    best_validation = physical_metrics(case, x_validation, u_validation)
    best_step = 0
    history = [{"step": 0, **best_validation}]
    if int(steps) == 0:
        return {
            "best_vector": best_vector,
            "best_step": best_step,
            "best_validation": best_validation,
            "history": history,
        }

    geometry = lift_values(case, x_train)
    dataset = TensorDataset(x_train, u_train, geometry["g"], geometry["phi"])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 1_000_003 + 91_019)
    loader = DataLoader(
        dataset,
        batch_size=min(int(batch_size), len(dataset)),
        shuffle=True,
        generator=generator,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(steps)),
        eta_min=float(minimum_learning_rate),
    )
    iterator = iter(loader)
    started = time.perf_counter()
    for step in range(1, int(steps) + 1):
        try:
            xb, ub, gb, phib = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            xb, ub, gb, phib = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        prediction = gb + phib * case.seg_adapt.forward(xb)
        loss = (prediction - ub).square().mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Non-finite Adam oracle loss at step {step}.")
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % int(checkpoint_every) == 0 or step == int(steps):
            validation = physical_metrics(case, x_validation, u_validation)
            entry = {
                "step": int(step),
                "train_batch_mse": float(loss.detach()),
                "learning_rate": float(scheduler.get_last_lr()[0]),
                **validation,
            }
            history.append(entry)
            if validation["l2re"] < best_validation["l2re"]:
                best_validation = validation
                best_vector = parameter_vector(parameters)
                best_step = int(step)
            if step % max(int(checkpoint_every), 1000) == 0 or step == int(steps):
                print(
                    f"[oracle Adam] step={step:5d} "
                    f"batch_mse={float(loss):.3e} val_l2={validation['l2re']:.7g}"
                )
    restore_parameter_vector(parameters, best_vector)
    return {
        "best_vector": best_vector,
        "best_step": best_step,
        "best_validation": best_validation,
        "history": history,
        "wall_s": time.perf_counter() - started,
    }


def run_lm(
    case,
    *,
    x_train,
    u_train,
    x_validation,
    u_validation,
    epochs: int,
    checkpoint_every: int,
    incumbent_vector: torch.Tensor,
    incumbent_validation: dict[str, float],
    linear_refinement: bool,
    quadratic_extrapolation: bool,
) -> dict[str, object]:
    geometry = lift_values(case, x_train)
    phi = geometry["phi"]
    if bool((phi <= 0.0).any()):
        raise RuntimeError("Hard-lift phi must be positive on oracle interior points.")
    correction_target = (u_train - geometry["g"]) / phi
    target_sigma = 1.0 / phi
    loader = DataLoader(
        TensorDataset(x_train, correction_target, target_sigma),
        batch_size=len(x_train),
        shuffle=False,
    )
    provider = case.nestynet.adaptors.SegmentedAdaptor(
        case.model,
        segments=torch.arange(case.NUM_SEGMENTS, device=case.device),
    )
    provider.skip_jac_sanity = True

    def factory(_optimizer):
        return case.nestynet.optimizer.ResidualsModule(
            [provider],
            loader,
            case.device,
            normalization="mean",
        )

    cfg = case.nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        force_simultaneous_solution=True,
        max_iter=max(1, int(epochs)),
        chisq_tol=0.0,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        spla_enable=False,
        use_quadratic_extrapolation=bool(quadratic_extrapolation),
        linear_refinement=bool(linear_refinement),
        auto_enable_linear_refinement=bool(linear_refinement),
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
    )
    optimizer = case.nestynet.optimizer.Predictive_LM_Optimizer(
        list(case.model.parameters()),
        [factory],
        cfg=cfg,
    )
    best_vector = optimizer.parameter_vector()
    best_validation = dict(incumbent_validation)
    best_iteration = 0
    history = [{"iteration": 0, **best_validation}]
    final_loss = None
    started = time.perf_counter()
    for iteration in range(1, int(epochs) + 1):
        final_loss, _ = optimizer.step()
        if iteration % int(checkpoint_every) == 0 or iteration == int(epochs):
            validation = physical_metrics(case, x_validation, u_validation)
            history.append(
                {
                    "iteration": int(iteration),
                    "training_mse": float(final_loss),
                    **validation,
                }
            )
            if validation["l2re"] < best_validation["l2re"]:
                best_validation = validation
                best_vector = optimizer.parameter_vector()
                best_iteration = int(iteration)
            print(
                f"[oracle LM] iter={iteration:4d} "
                f"train_mse={float(final_loss):.3e} val_l2={validation['l2re']:.7g}"
            )
        if optimizer.state["halt"]:
            break
    optimizer.load_parameter_vector(best_vector)
    return {
        "optimizer": optimizer,
        "best_vector": best_vector,
        "best_iteration": best_iteration,
        "best_validation": best_validation,
        "completed_iterations": int(iteration if int(epochs) else 0),
        "final_loss": None if final_loss is None else float(final_loss),
        "history": history,
        "wall_s": time.perf_counter() - started,
    }


def physics_diagnostics(case, points: torch.Tensor, *, batch_size: int = 1024) -> dict[str, float]:
    laplacian = []
    for chunk in points.split(max(1, int(batch_size))):
        if case.USE_HARD_BC:
            laplacian.append(case.hard_solution_jet(chunk)["laplacian"])
        else:
            zero = torch.zeros(chunk.size(0), 1, device=chunk.device, dtype=chunk.dtype)
            cache = case.seg_adapt.build_cache((chunk, zero))
            laplacian.append(
                case.seg_adapt.base_model.grad_grad_trace_from_cache(cache)
            )
    residual = torch.cat(laplacian, dim=0).reshape(-1)
    boundary = case.BC_POINTS.to(device=case.device, dtype=case.dtype)
    boundary_target = case.boundary_target(boundary)
    boundary_prediction = physical_prediction(case, boundary)
    boundary_error = boundary_prediction - boundary_target
    return {
        "domain_point_count": int(points.size(0)),
        "laplacian_mse": float(residual.square().mean()),
        "laplacian_rms": float(residual.square().mean().sqrt()),
        "laplacian_max_abs": float(residual.abs().max()),
        "boundary_point_count": int(boundary.size(0)),
        "boundary_rmse": float(boundary_error.square().mean().sqrt()),
        "boundary_max_abs": float(boundary_error.abs().max()),
    }


def main() -> int:
    args = parse_args()
    validate_args(args)
    configure_environment(args)

    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(example_dir))

    import poisson2d_c as case
    from poisson2d_c_oracle import Poisson2DCMFSOracle

    oracle = Poisson2DCMFSOracle()
    boundary_oracle = oracle.boundary_error(points_per_component=4096)
    if (
        not all(math.isfinite(float(value)) for value in boundary_oracle.values())
        or boundary_oracle["max_abs"] > 1.0e-8
    ):
        raise RuntimeError("MFS oracle failed its independent boundary check.")

    x_train = case.seeded_d4_domain_points(
        args.train_points,
        stream=30_000,
        sampler="sobol",
    )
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
    overlaps = {
        "train_validation": overlap_count(x_train, x_validation),
        "train_test": overlap_count(x_train, x_test),
        "validation_test": overlap_count(x_validation, x_test),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Oracle capacity clouds overlap: {overlaps}")

    u_train = oracle.evaluate(x_train)
    u_validation = oracle.evaluate(x_validation)
    u_test = oracle.evaluate(x_test)
    if args.initialization == "greedy":
        canonical = greedy_initialize(case, x_train, u_train)
    else:
        canonical = amplitude_only_initialize(
            case,
            x_train,
            u_train,
            rcond=args.canonical_rcond,
        )
        canonical["kind"] = "amplitude_only"
    canonical_validation = physical_metrics(case, x_validation, u_validation)
    parameters = list(case.model.parameters())
    canonical_vector = parameter_vector(parameters)

    adam = run_adam(
        case,
        x_train=x_train,
        u_train=u_train,
        x_validation=x_validation,
        u_validation=u_validation,
        steps=args.adam_steps,
        batch_size=args.adam_batch_size,
        learning_rate=args.adam_lr,
        minimum_learning_rate=args.adam_min_lr,
        checkpoint_every=args.adam_checkpoint_every,
        seed=args.seed,
    )
    adam_vector = adam.pop("best_vector")
    restore_parameter_vector(parameters, adam_vector)
    lm = run_lm(
        case,
        x_train=x_train,
        u_train=u_train,
        x_validation=x_validation,
        u_validation=u_validation,
        epochs=args.lm_epochs,
        checkpoint_every=args.lm_checkpoint_every,
        incumbent_vector=adam_vector,
        incumbent_validation=adam["best_validation"],
        linear_refinement=bool(args.linear_refinement),
        quadratic_extrapolation=bool(args.quadratic_extrapolation),
    )
    lm.pop("optimizer")
    lm.pop("best_vector")

    selected_train = physical_metrics(case, x_train, u_train)
    selected_validation = physical_metrics(case, x_validation, u_validation)
    selected_test = physical_metrics(case, x_test, u_test)
    passed = bool(selected_test["l2re"] <= SOTA_L2RE)
    physics = physics_diagnostics(case, x_physics)

    official = None
    official_reference_loaded = False
    if passed and args.reveal_reference_on_pass:
        x_reference, u_reference = case.load_reference_cloud(
            device=case.device,
            dtype=case.dtype,
        )
        official_reference_loaded = True
        official = physical_metrics(case, x_reference, u_reference)
        oracle_reference = oracle.evaluate(x_reference)
        official["oracle_vs_reference_l2re"] = relative_l2(
            oracle_reference,
            u_reference,
        )
        official["point_count"] = int(x_reference.size(0))

    payload = {
        "case_name": case.CASE_NAME,
        "experiment": "oracle-supervised capacity upper bound",
        "not_a_pinn_result": True,
        "seed": int(args.seed),
        "target_l2re": SOTA_L2RE,
        "passed_oracle_test": passed,
        "official_reference_loaded": official_reference_loaded,
        "config": {
            "segments": int(args.segments),
            "segment_width": int(case.model.seg_width),
            "parameter_count": int(sum(parameter.numel() for parameter in parameters)),
            "model_scale": float(args.model_scale),
            "dtype": str(case.dtype),
            "boundary_mode": str(args.boundary_mode),
            "hard_boundary_lift": bool(case.USE_HARD_BC),
            "initialization": str(args.initialization),
            "linear_refinement": bool(args.linear_refinement),
            "quadratic_extrapolation": bool(args.quadratic_extrapolation),
            "train_points": int(args.train_points),
            "validation_points": int(args.validation_points),
            "test_points": int(args.test_points),
            "physics_points": int(args.physics_points),
            "adam_steps": int(args.adam_steps),
            "adam_batch_size": int(args.adam_batch_size),
            "adam_lr": float(args.adam_lr),
            "adam_min_lr": float(args.adam_min_lr),
            "lm_epochs": int(args.lm_epochs),
            "canonical_rcond": float(args.canonical_rcond),
        },
        "oracle": {
            "kind": "D4-symmetrized harmonic method of fundamental solutions",
            "coefficient_hash": oracle.coefficient_hash,
            "rank": int(oracle.rank),
            "source_count": int(oracle.sources.shape[0]),
            "boundary_check": boundary_oracle,
        },
        "clouds": {
            "train_hash": tensor_hash(x_train, u_train),
            "validation_hash": tensor_hash(x_validation, u_validation),
            "test_hash": tensor_hash(x_test, u_test),
            "physics_hash": tensor_hash(x_physics),
            "overlap_counts": overlaps,
        },
        "canonical": {
            **canonical,
            "validation": canonical_validation,
            "parameter_hash": tensor_hash(canonical_vector),
        },
        "adam": adam,
        "lm": lm,
        "selected": {
            "train": selected_train,
            "validation": selected_validation,
            "test": selected_test,
            "parameter_hash": tensor_hash(parameter_vector(parameters)),
        },
        "physics_diagnostics": physics,
        "official_reference": official,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        f"[{case.CASE_NAME} oracle capacity] "
        f"test_l2={selected_test['l2re']:.9g} pass={passed}"
    )
    if official is not None:
        print(f"[{case.CASE_NAME}] official_l2={official['l2re']:.9g}")
    print(f"[{case.CASE_NAME}] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
