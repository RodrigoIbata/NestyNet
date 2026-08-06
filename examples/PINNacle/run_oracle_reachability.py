# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
"""Leakage-separated oracle reachability for analytic PINNacle solutions.

This is a supervised representation/optimizer diagnostic, not a PINN solve.
The model sees exact solution values (and, in Sobolev modes, exact input
derivatives) on a training cloud.  Model selection uses a disjoint validation
cloud and final metrics are evaluated once on an untouched test cloud.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=(
            "PNd",
            "HNd",
            "Wave1d-C",
            "Heat2d-MS",
            "Wave2d-MS",
            "PInv",
            "Burgers1d",
            "HInv",
        ),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("value", "sobolev1", "sobolev2"), default="value")
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--segment-width", type=int)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument(
        "--coordinate-map",
        choices=("raw", "heat2d-ms-fourier", "wave2d-ms-fourier"),
        default="raw",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-points", type=int, default=4096)
    parser.add_argument("--validation-points", type=int, default=4096)
    parser.add_argument("--test-points", type=int, default=8192)
    parser.add_argument("--boundary-points", type=int, default=2048)
    parser.add_argument("--lm-epochs", type=int, default=800)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-output", type=Path)
    parser.add_argument("--warm-start-checkpoint", type=Path)
    parser.add_argument("--reveal-official-reference", action="store_true")
    return parser.parse_args()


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
    numerator = torch.linalg.vector_norm((prediction - target).reshape(-1))
    denominator = torch.linalg.vector_norm(target.reshape(-1)).clamp_min(1.0e-30)
    return float(numerator / denominator)


def error_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float | None]:
    error = prediction - target
    target_norm = torch.linalg.vector_norm(target.reshape(-1))
    return {
        # A relative error is undefined for homogeneous zero targets such as
        # Wave1d-C's Dirichlet boundary and initial velocity.  RMSE and L_inf
        # remain meaningful there; emitting ``None`` avoids a clamp-generated
        # pseudo-relative error of order 1e30.
        "l2re": (
            relative_l2(prediction, target)
            if float(target_norm) > 1.0e-14
            else None
        ),
        "rmse": float(error.square().mean().sqrt()),
        "max_abs": float(error.abs().max()),
    }


def target_rms(value: torch.Tensor) -> torch.Tensor:
    return value.square().mean(dim=0).sqrt().clamp_min(1.0e-8)


def augmented_target(registry, case, x: torch.Tensor, mode: str) -> torch.Tensor:
    columns = [registry.oracle_value(case, x)]
    if mode in {"sobolev1", "sobolev2"}:
        columns.append(registry.oracle_gradient(case, x))
    if mode == "sobolev2":
        columns.append(registry.oracle_hessian_diag(case, x))
    return torch.cat(columns, dim=1)


def predict_jet(
    provider,
    points: torch.Tensor,
    *,
    output_dim: int = 1,
    batch_size: int = 2048,
):
    values: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    hessian_diags: list[torch.Tensor] = []
    with torch.no_grad():
        for chunk in points.split(max(1, int(batch_size))):
            values.append(provider.forward(chunk))
            output_gradients = []
            output_diagonals = []
            for output in range(int(output_dim)):
                output_gradients.append(provider.grad(chunk, out_dim=output))
                diagonal_fn = getattr(provider, "grad_grad_diag", None)
                if callable(diagonal_fn):
                    output_diagonals.append(
                        diagonal_fn(
                            chunk,
                            out_dim=output,
                            input_dims=tuple(range(int(chunk.shape[1]))),
                        )
                    )
                else:
                    hessian = provider.grad_grad(chunk, out_dim=output)
                    output_diagonals.append(
                        hessian.diagonal(dim1=-2, dim2=-1)
                    )
            if int(output_dim) == 1:
                gradients.append(output_gradients[0])
                hessian_diags.append(output_diagonals[0])
            else:
                gradients.append(torch.stack(output_gradients, dim=1))
                hessian_diags.append(torch.stack(output_diagonals, dim=1))
    return torch.cat(values), torch.cat(gradients), torch.cat(hessian_diags)


def jet_metrics(registry, case, provider, points: torch.Tensor) -> dict[str, object]:
    value_true = registry.oracle_value(case, points)
    grad_true = registry.oracle_gradient(case, points)
    hdiag_true = registry.oracle_hessian_diag(case, points)
    value_pred, grad_pred, hdiag_pred = predict_jet(
        provider, points, output_dim=case.output_dim
    )
    pde_residual = registry.pde_residual_from_jet(
        case,
        points,
        grad_pred,
        hdiag_pred,
        value_pred,
    )
    oracle_pde_residual = registry.pde_residual_from_jet(
        case,
        points,
        grad_true,
        hdiag_true,
        value_true,
    )
    value_rms = value_true.square().mean().sqrt().clamp_min(1.0e-30)
    result = {
        "value": error_metrics(value_pred, value_true),
        "gradient": error_metrics(grad_pred, grad_true),
        "hessian_diagonal": error_metrics(hdiag_pred, hdiag_true),
        "pde": {
            "rms": float(pde_residual.square().mean().sqrt()),
            "max_abs": float(pde_residual.abs().max()),
            "normalized_rms": float(pde_residual.square().mean().sqrt() / value_rms),
            "oracle_normalized_rms": float(
                oracle_pde_residual.square().mean().sqrt() / value_rms
            ),
            "error_from_oracle_residual_normalized_rms": float(
                (pde_residual - oracle_pde_residual).square().mean().sqrt()
                / value_rms
            ),
        },
    }
    if case.output_dim == 2:
        result["value_channels"] = {
            "state": error_metrics(value_pred[:, 0:1], value_true[:, 0:1]),
            "coefficient": error_metrics(value_pred[:, 1:2], value_true[:, 1:2]),
        }
    return result


def selection_score(metrics: dict[str, object], mode: str) -> float:
    scores = [float(metrics["value"]["l2re"])]
    if mode in {"sobolev1", "sobolev2"}:
        scores.append(float(metrics["gradient"]["l2re"]))
    if mode == "sobolev2":
        scores.append(float(metrics["hessian_diagonal"]["l2re"]))
    return float(sum(scores) / len(scores))


def boundary_metrics(registry, case, provider, sets: dict[str, torch.Tensor]) -> dict[str, object]:
    result: dict[str, object] = {}
    if case.name == "PNd":
        points = sets["boundary"]
        result["dirichlet"] = error_metrics(
            provider.forward(points),
            registry.oracle_value(case, points),
        )
    elif case.name == "HNd":
        flux_points = sets["flux"]
        predicted_gradient = provider.grad(flux_points, out_dim=0)
        predicted_flux = (predicted_gradient[:, :5] * flux_points[:, :5]).sum(dim=1, keepdim=True)
        result["neumann_flux"] = error_metrics(
            predicted_flux,
            registry.oracle_value(case, flux_points),
        )
        initial = sets["initial"]
        result["initial_value"] = error_metrics(
            provider.forward(initial),
            registry.oracle_value(case, initial),
        )
    elif case.name == "Wave1d-C":
        boundary = sets["boundary"]
        result["dirichlet"] = error_metrics(
            provider.forward(boundary),
            registry.oracle_value(case, boundary),
        )
        initial = sets["initial"]
        result["initial_value"] = error_metrics(
            provider.forward(initial),
            registry.oracle_value(case, initial),
        )
        predicted_velocity = provider.grad(initial, out_dim=0)[:, 1:2]
        result["initial_velocity"] = error_metrics(
            predicted_velocity,
            registry.oracle_gradient(case, initial)[:, 1:2],
        )
    elif case.name in {"Heat2d-MS", "Wave2d-MS"}:
        boundary = sets["boundary"]
        result["dirichlet"] = error_metrics(
            provider.forward(boundary),
            registry.oracle_value(case, boundary),
        )
        initial = sets["initial"]
        result["initial_value"] = error_metrics(
            provider.forward(initial),
            registry.oracle_value(case, initial),
        )
    elif case.name == "PInv":
        points = sets["boundary"]
        prediction = provider.forward(points)
        target = registry.oracle_value(case, points)
        result["coefficient_dirichlet"] = error_metrics(
            prediction[:, 1:2], target[:, 1:2]
        )
    elif case.name == "HInv":
        points = sets["boundary"]
        prediction = provider.forward(points)
        target = registry.oracle_value(case, points)
        result["coefficient_dirichlet"] = error_metrics(
            prediction[:, 1:2], target[:, 1:2]
        )
    elif case.name == "Burgers1d":
        boundary = sets["boundary"]
        result["dirichlet"] = error_metrics(
            provider.forward(boundary), registry.oracle_value(case, boundary)
        )
        initial = sets["initial"]
        result["initial_value"] = error_metrics(
            provider.forward(initial), registry.oracle_value(case, initial)
        )
    else:  # pragma: no cover - guarded by registry
        raise KeyError(case.name)
    return result


def reveal_official_reference(registry, case, provider, *, device, dtype):
    """Evaluate a frozen model on official data loaded only after testing."""
    if case.name not in {"Heat2d-MS", "Burgers1d"}:
        raise ValueError("Official post-reveal evaluation is not implemented for this case")
    from official_assets import load_official_comsol_grid_table

    asset_name, spatial_dim = (
        ("heat_multiscale.dat", 2)
        if case.name == "Heat2d-MS"
        else ("burgers1d.dat", 1)
    )
    xy_np, times_np, values_np = load_official_comsol_grid_table(
        asset_name, spatial_dim=spatial_dim
    )
    xy = torch.as_tensor(xy_np, device=device, dtype=dtype)
    times = torch.as_tensor(times_np, device=device, dtype=dtype)
    values = torch.as_tensor(values_np, device=device, dtype=dtype)
    points = torch.cat(
        [
            xy.repeat(len(times), 1),
            times.repeat_interleave(len(xy)).reshape(-1, 1),
        ],
        dim=1,
    )
    target = values.T.reshape(-1, 1)
    prediction = torch.cat(
        [provider.forward(chunk) for chunk in points.split(8192)], dim=0
    )
    exact = registry.oracle_value(case, points)
    return {
        "loaded_after_frozen_test": True,
        "point_count": int(len(points)),
        "model_vs_official": error_metrics(prediction, target),
        "exact_oracle_vs_official": error_metrics(exact, target),
        "model_vs_exact_on_official_nodes": error_metrics(prediction, exact),
    }


def main() -> int:
    args = parse_args()
    for name in (
        "segments",
        "train_points",
        "validation_points",
        "test_points",
        "boundary_points",
        "lm_epochs",
        "checkpoint_every",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.segment_width is not None and int(args.segment_width) <= 0:
        raise ValueError("segment-width must be positive")

    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(example_dir))

    import oracle_reachability_registry as registry

    import nestynet
    from nestynet.default_setup import dtype, initialize_environment

    initialize_environment(seed=int(args.seed))
    torch.set_default_dtype(dtype)
    device = torch.device(args.device)
    case = registry.get_case(args.case)
    if case.output_dim != 1 and args.mode != "value":
        raise ValueError("multi-output oracle cases currently support value mode only")

    train = registry.sample_points(
        case, args.train_points, seed=args.seed, stream=10, device=device, dtype=dtype
    )
    validation = registry.sample_points(
        case, args.validation_points, seed=args.seed, stream=20, device=device, dtype=dtype
    )
    test = registry.sample_points(
        case, args.test_points, seed=args.seed, stream=30, device=device, dtype=dtype
    )
    boundary = registry.boundary_sets(
        case, args.boundary_points, seed=args.seed, stream=40, device=device, dtype=dtype
    )
    y_train = augmented_target(registry, case, train, args.mode)

    coordinate_map = None
    model_input_dim = case.input_dim
    if args.coordinate_map == "heat2d-ms-fourier":
        if case.name != "Heat2d-MS":
            raise ValueError("heat2d-ms-fourier is only defined for Heat2d-MS")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=10, period=1.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=1, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([2]),
            ],
            name="heat2d_ms_fourier_x10_y1_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[:1]).shape[1])
    elif args.coordinate_map == "wave2d-ms-fourier":
        if case.name != "Wave2d-MS":
            raise ValueError("wave2d-ms-fourier is only defined for Wave2d-MS")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=1, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=2, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=1, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([0, 1]),
            ]
        )
        model_input_dim = int(coordinate_map.forward(train[:1]).shape[1])

    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        int(case.output_dim),
        model_input_dim,
        int(args.segments),
        float(args.model_scale),
        dtype,
        device,
        seg_width=args.segment_width,
    ).to(device=device, dtype=dtype)
    base_provider = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(int(args.segments), device=device),
    )
    inference_provider = (
        base_provider
        if coordinate_map is None
        else nestynet.adaptors.CoordinateMapAdaptor(base_provider, coordinate_map)
    )
    inference_provider.skip_jac_sanity = True

    canonical: dict[str, object] = {}
    canonical_wall_s = 0.0
    if args.warm_start_checkpoint is None:
        canonical_started = time.perf_counter()
        canonical_train = (
            train if coordinate_map is None else coordinate_map.forward(train)
        )
        canonical = base_provider.base_model.canonical_init_greedy(
            canonical_train,
            y_train[:, : case.output_dim],
            segments=list(range(int(args.segments))),
            affine_first=True,
            ridge=1.0e-6,
            bias_mode="quantile",
            orthogonalize=True,
            update_seed=True,
            collect_metrics=True,
        )
        canonical_wall_s = time.perf_counter() - canonical_started

    if args.mode == "value":
        training_provider = inference_provider
        scales = {
            "value": [
                float(value)
                for value in (1.0 / target_rms(y_train[:, : case.output_dim]))
            ]
        }
    else:
        gradient = y_train[:, 1 : 1 + case.input_dim]
        hessian_pairs = (
            tuple((axis, axis) for axis in range(case.input_dim))
            if args.mode == "sobolev2"
            else ()
        )
        hessian = y_train[:, 1 + case.input_dim :] if args.mode == "sobolev2" else None
        value_scale = float(1.0 / target_rms(y_train[:, :1]))
        grad_scales = 1.0 / target_rms(gradient)
        hess_scales = 1.0 / target_rms(hessian) if hessian is not None else None
        training_provider = nestynet.adaptors.SobolevGradientAdaptor(
            inference_provider,
            axes=tuple(range(case.input_dim)),
            value_scale=value_scale,
            grad_scales=grad_scales,
            hess_pairs=hessian_pairs,
            hess_weight=1.0 if args.mode == "sobolev2" else 0.0,
            hess_scales=hess_scales,
        )
        scales = {
            "value": value_scale,
            "gradient": [float(v) for v in grad_scales],
            "hessian_diagonal": (
                [float(v) for v in hess_scales] if hess_scales is not None else None
            ),
        }

    loader = DataLoader(
        TensorDataset(train, y_train),
        batch_size=len(train),
        shuffle=False,
    )

    def factory(_optimizer):
        return nestynet.optimizer.ResidualsModule(
            [training_provider],
            loader,
            device,
            normalization="mean",
        )

    cfg = nestynet.optimizer.LMConfig(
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
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory],
        cfg=cfg,
    )

    warm_start: dict[str, object] | None = None
    if args.warm_start_checkpoint is not None:
        saved = torch.load(
            args.warm_start_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        required = {
            "case": case.name,
            "segments": int(args.segments),
            "input_dim": int(case.input_dim),
            "output_dim": int(case.output_dim),
        }
        mismatches = {
            key: {"expected": expected, "found": saved.get(key)}
            for key, expected in required.items()
            if saved.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"warm-start checkpoint architecture mismatch: {mismatches}")
        vector = saved["parameter_vector"].to(device=device, dtype=dtype)
        if int(vector.numel()) != int(optimizer.parameter_vector().numel()):
            raise ValueError(
                "warm-start parameter length mismatch: "
                f"{int(vector.numel())} != {int(optimizer.parameter_vector().numel())}"
            )
        optimizer.load_parameter_vector(vector)
        warm_start = {
            "path": str(args.warm_start_checkpoint),
            "source_mode": saved.get("mode"),
            "parameter_hash": saved.get("parameter_hash"),
        }

    initial_validation = jet_metrics(registry, case, inference_provider, validation)
    best_score = selection_score(initial_validation, args.mode)
    best_vector = optimizer.parameter_vector()
    best_iteration = 0
    history = []
    final_loss = None
    started = time.perf_counter()
    iteration = 0
    for iteration in range(1, int(args.lm_epochs) + 1):
        final_loss, _ = optimizer.step()
        if iteration % int(args.checkpoint_every) == 0 or iteration == int(args.lm_epochs):
            metrics = jet_metrics(registry, case, inference_provider, validation)
            score = selection_score(metrics, args.mode)
            selected = score < best_score
            if selected:
                best_score = score
                best_vector = optimizer.parameter_vector()
                best_iteration = int(iteration)
            history.append(
                {
                    "iteration": int(iteration),
                    "training_mse": float(final_loss),
                    "validation_score": score,
                    "validation_value_l2re": float(metrics["value"]["l2re"]),
                    "validation_gradient_l2re": float(metrics["gradient"]["l2re"]),
                    "validation_hessian_diagonal_l2re": float(
                        metrics["hessian_diagonal"]["l2re"]
                    ),
                    "selected": bool(selected),
                }
            )
            print(
                f"[oracle reachability] {case.name} {args.mode} iter={iteration:4d} "
                f"score={score:.7g} value={metrics['value']['l2re']:.7g}"
            )
        if optimizer.state["halt"]:
            break
    optimizer.load_parameter_vector(best_vector)

    train_metrics = jet_metrics(registry, case, inference_provider, train)
    validation_metrics = jet_metrics(registry, case, inference_provider, validation)
    test_metrics = jet_metrics(registry, case, inference_provider, test)
    boundary_result = boundary_metrics(registry, case, inference_provider, boundary)
    official_reference = (
        reveal_official_reference(
            registry,
            case,
            inference_provider,
            device=device,
            dtype=dtype,
        )
        if args.reveal_official_reference
        else None
    )
    test_value_l2re = float(test_metrics["value"]["l2re"])
    r_cap = test_value_l2re / float(case.target_l2re)
    r_train = (
        float(case.physics_l2re) / test_value_l2re
        if case.physics_l2re is not None
        else None
    )
    parameter_vector = optimizer.parameter_vector()
    parameter_hash = tensor_hash(parameter_vector)
    checkpoint_output = (
        args.output.with_suffix(".pt")
        if args.checkpoint_output is None
        else args.checkpoint_output
    )
    checkpoint_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "parameter_vector": parameter_vector.detach().cpu(),
            "parameter_hash": parameter_hash,
            "restore_contract": (
                "TSOP parameter vector for the recorded NestyNet architecture; "
                "restore through Predictive_LM_Optimizer.load_parameter_vector"
            ),
            "case": case.name,
            "mode": args.mode,
            "segments": int(args.segments),
            "segment_width": int(model.seg_width),
            "input_dim": int(case.input_dim),
            "output_dim": int(case.output_dim),
            "model_scale": float(args.model_scale),
            "coordinate_map": str(args.coordinate_map),
            "model_input_dim": int(model_input_dim),
            "dtype": str(dtype),
            "device_used": str(device),
        },
        checkpoint_output,
    )

    canonical_metrics = canonical.get("_canonical_metrics", {})
    payload = {
        "case_name": case.name,
        "experiment": "analytic-oracle supervised reachability",
        "not_a_pinn_result": True,
        "official_reference_loaded_during_training_or_selection": False,
        "mode": args.mode,
        "passed_value_target": bool(r_cap < 1.0),
        "comparison": {
            "target_l2re": float(case.target_l2re),
            "target_label": case.target_label,
            "target_source": case.target_source,
            "target_is_rounded_published_value": True,
            "r_cap": r_cap,
            "physics_l2re": case.physics_l2re,
            "r_train": r_train,
        },
        "config": {
            "seed": int(args.seed),
            "segments": int(args.segments),
            "segment_width": int(model.seg_width),
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "input_dim": int(case.input_dim),
            "model_input_dim": int(model_input_dim),
            "model_scale": float(args.model_scale),
            "coordinate_map": str(args.coordinate_map),
            "train_points": int(args.train_points),
            "validation_points": int(args.validation_points),
            "test_points": int(args.test_points),
            "boundary_points": int(args.boundary_points),
            "lm_epochs": int(args.lm_epochs),
            "checkpoint_every": int(args.checkpoint_every),
            "dtype": str(dtype),
            "device_used": str(device),
            "initialization": (
                "checkpoint warm start"
                if warm_start is not None
                else "supervised greedy canonical, orthogonalize=True"
            ),
            "warm_start": warm_start,
            "selection_metric": (
                "validation value L2RE"
                if args.mode == "value"
                else "mean validation relative L2 over supervised jet channels"
            ),
            "channel_scales": scales,
            "linear_refinement": True,
            "quadratic_extrapolation": True,
            "force_simultaneous_solution": False,
        },
        "clouds": {
            "train_hash": tensor_hash(train, y_train),
            "validation_hash": tensor_hash(
                validation, augmented_target(registry, case, validation, args.mode)
            ),
            "test_hash": tensor_hash(test, augmented_target(registry, case, test, args.mode)),
            "train_validation_overlap": overlap_count(train, validation),
            "train_test_overlap": overlap_count(train, test),
            "validation_test_overlap": overlap_count(validation, test),
        },
        "canonical": {
            "performed": bool(warm_start is None),
            "wall_s": canonical_wall_s,
            "objective_pre": canonical_metrics.get("objective_pre"),
            "objective_post": canonical_metrics.get("objective_post"),
            "initial_validation": initial_validation,
        },
        "optimization": {
            "completed_iterations": int(iteration),
            "selected_iteration": int(best_iteration),
            "selected_validation_score": best_score,
            "final_loss": float(final_loss),
            "wall_s": time.perf_counter() - started,
            "history": history,
        },
        "selected": {
            "train": train_metrics,
            "validation": validation_metrics,
            "test": test_metrics,
            "boundary_and_initial": boundary_result,
            "parameter_hash": parameter_hash,
        },
        "official_reference_after_reveal": official_reference,
        "checkpoint": {
            "path": str(checkpoint_output),
            "parameter_hash": parameter_hash,
            "restore_contract": "optimizer TSOP parameter vector",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[{case.name}] mode={args.mode} test={test_value_l2re:.9g} "
        f"target={case.target_l2re:.9g} R_cap={r_cap:.6g} "
        f"pass={r_cap < 1.0}"
    )
    print(f"[{case.name}] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
