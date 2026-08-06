# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from common import (
    clone_module_state,
    clone_rng_state,
    configure_runtime_caches,
    count_parameters,
    env_bool,
    env_float,
    env_int,
    restore_rng_state,
    run_adam_phase,
    select_device,
    validate_opt_schedule,
    write_summary,
)
from geometry import (
    box_minus_circles_boundary_points,
    outside_circles_mask,
    sample_box_minus_circles,
)
from metrics import relative_l2_error, residual_summary, rmse
from official_assets import load_official_ref_array, official_repo_status

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Poisson2d-C"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_POISSON2D_C_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


SEED = env_int("PINNACLE_POISSON2D_C_SEED", 42)
prng_global = initialize_environment(seed=SEED)
device = select_device()
torch.set_default_dtype(dtype)


BOUNDS = (-0.5, 0.5, -0.5, 0.5)
CIRCLES = (
    (0.3, 0.3, 0.1),
    (-0.3, 0.3, 0.1),
    (0.3, -0.3, 0.1),
    (-0.3, -0.3, 0.1),
)
REF_FILENAME = "poisson1_cg_data.dat"
OUTER_BC_VALUE = 1.0
INNER_BC_VALUE = 0.0
BOUNDARY_ATOL = env_float("PINNACLE_POISSON2D_C_BOUNDARY_ATOL", 1e-9)
USE_HARD_BC = env_bool("PINNACLE_POISSON2D_C_HARD_BC", True)
HARD_BC_BARRIER_SCALE = env_float("PINNACLE_POISSON2D_C_HARD_BC_BARRIER_SCALE", 1.0)
# q_outer has normal scale 0.16 at the circle-center coordinate; multiplying
# by 1/0.16 makes it comparable to the signed circle levels near a boundary.
HARD_BC_BLEND_SCALE = env_float("PINNACLE_POISSON2D_C_HARD_BC_BLEND_SCALE", 6.25)
HARD_BC_ZERO_CORRECTION_INIT = env_bool("PINNACLE_POISSON2D_C_HARD_BC_ZERO_CORRECTION_INIT", True)

NUM_SEGMENTS = env_int("PINNACLE_POISSON2D_C_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_POISSON2D_C_MODEL_SCALE", 0.1)
N_COLLOCATION = env_int("PINNACLE_POISSON2D_C_COLL", 4096)
N_BC = env_int("PINNACLE_POISSON2D_C_N_BC", 768)
PDE_WEIGHT = env_float("PINNACLE_POISSON2D_C_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_POISSON2D_C_BC_WEIGHT", 20.0)
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_POISSON2D_C_OPT_SCHEDULE",
    os.environ.get("PINNACLE_POISSON2D_C_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
LM_EPOCHS = env_int("PINNACLE_POISSON2D_C_LM_EPOCHS", env_int("PINNACLE_POISSON2D_C_EPOCHS", 800))
ADAM_EPOCHS = env_int("PINNACLE_POISSON2D_C_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_POISSON2D_C_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_POISSON2D_C_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_POISSON2D_C_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_POISSON2D_C_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_POISSON2D_C_PRINT_EVERY", 25)
N_OUTER_EDGE = env_int("PINNACLE_POISSON2D_C_N_OUTER_EDGE", 96)
N_PER_CIRCLE = env_int("PINNACLE_POISSON2D_C_N_PER_CIRCLE", 96)
N_VAL = env_int("PINNACLE_POISSON2D_C_N_VAL", 4096)
# Direct LM is substantially more reliable on a fixed least-squares problem;
# the soft-boundary ablation retains its historical resampling default.
STATIC_POINTS = env_bool("PINNACLE_POISSON2D_C_STATIC_POINTS", USE_HARD_BC)
RAR_ENABLED = env_bool("PINNACLE_POISSON2D_C_RAR", False)
RAR_WARMUP_EPOCHS = env_int("PINNACLE_POISSON2D_C_RAR_WARMUP_EPOCHS", 250)
RAR_ROUNDS = env_int("PINNACLE_POISSON2D_C_RAR_ROUNDS", 2)
RAR_POOL_SIZE = env_int("PINNACLE_POISSON2D_C_RAR_POOL_SIZE", 32768)
RAR_MODE = os.environ.get("PINNACLE_POISSON2D_C_RAR_MODE", "add").strip().lower()
RAR_ADD_POINTS = env_int("PINNACLE_POISSON2D_C_RAR_ADD_POINTS", 512)
RAR_ANCHOR_FRACTION = env_float("PINNACLE_POISSON2D_C_RAR_ANCHOR_FRACTION", 0.25)
RAR_RETAIN_FRACTION = env_float("PINNACLE_POISSON2D_C_RAR_RETAIN_FRACTION", 0.50)
RAR_EXPLOIT_FRACTION = env_float("PINNACLE_POISSON2D_C_RAR_EXPLOIT_FRACTION", 0.75)
RAR_SCORE_BATCH_SIZE = env_int("PINNACLE_POISSON2D_C_RAR_SCORE_BATCH_SIZE", 4096)
PINNED_POINTS = env_bool("PINNACLE_POISSON2D_C_PINNED_POINTS", False)
PINNED_D4_POINTS = env_bool("PINNACLE_POISSON2D_C_PINNED_D4_POINTS", False)
PINNED_SAMPLER = os.environ.get("PINNACLE_POISSON2D_C_PINNED_SAMPLER", "sobol").strip().lower()
RAR_D4_ORBITS = env_bool("PINNACLE_POISSON2D_C_RAR_D4_ORBITS", False)
IMPORTANCE_ADAPTIVE_ENABLED = env_bool(
    "PINNACLE_POISSON2D_C_IMPORTANCE_ADAPTIVE", False
)
IMPORTANCE_WARMUP_EPOCHS = env_int(
    "PINNACLE_POISSON2D_C_IMPORTANCE_WARMUP_EPOCHS", 400
)
IMPORTANCE_ROUNDS = env_int("PINNACLE_POISSON2D_C_IMPORTANCE_ROUNDS", 2)
IMPORTANCE_POOL_SIZE = env_int("PINNACLE_POISSON2D_C_IMPORTANCE_POOL_SIZE", 32768)
IMPORTANCE_SAMPLE_COUNT = env_int(
    "PINNACLE_POISSON2D_C_IMPORTANCE_SAMPLE_COUNT", N_COLLOCATION
)
IMPORTANCE_ADAPTIVE_FRACTION = env_float(
    "PINNACLE_POISSON2D_C_IMPORTANCE_ADAPTIVE_FRACTION", 0.25
)
IMPORTANCE_SCORE_POWER = env_float("PINNACLE_POISSON2D_C_IMPORTANCE_SCORE_POWER", 1.0)
IMPORTANCE_SCORE_QUANTILE = env_float(
    "PINNACLE_POISSON2D_C_IMPORTANCE_SCORE_QUANTILE", 0.99
)
IMPORTANCE_LIKELIHOOD_RATIO_CAP = env_float(
    "PINNACLE_POISSON2D_C_IMPORTANCE_LIKELIHOOD_RATIO_CAP", 16.0
)
IMPORTANCE_D4_ORBITS = env_bool("PINNACLE_POISSON2D_C_IMPORTANCE_D4_ORBITS", False)
IMPORTANCE_RESTORE_BEST = env_bool(
    "PINNACLE_POISSON2D_C_IMPORTANCE_RESTORE_BEST", False
)
IMPORTANCE_CANDIDATE_SAMPLER = os.environ.get(
    "PINNACLE_POISSON2D_C_IMPORTANCE_CANDIDATE_SAMPLER", "random"
).strip().lower()
# Rebuilding the collocation cloud also restarts the finite least-squares
# problem seen by direct LM.  The three-seed control favors two *uniform*
# refreshes; residual-biased importance sampling remains an explicit opt-in.
UNIFORM_REFRESH_ENABLED = env_bool(
    "PINNACLE_POISSON2D_C_UNIFORM_REFRESH",
    USE_HARD_BC and not RAR_ENABLED and not IMPORTANCE_ADAPTIVE_ENABLED,
)
# Optional variational regularizer.  Its ResidualsModule coefficient is the
# physical energy coefficient lambda in
#   phi = 0.5 * mean((Delta u)^2) + lambda * 0.5 * mean(|grad u|^2).
# The energy cloud is fixed across all LM blocks and disjoint from the monitor.
DIRICHLET_REGULARIZATION_ENABLED = env_bool(
    "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION", False
)
DIRICHLET_REGULARIZATION_WEIGHT = env_float(
    "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_WEIGHT", 0.03
)
DIRICHLET_REGULARIZATION_POINTS = env_int(
    "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_POINTS", 4096
)
DIRICHLET_REGULARIZATION_D4 = env_bool(
    "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_D4", True
)
DIRICHLET_REGULARIZATION_SAMPLER = os.environ.get(
    "PINNACLE_POISSON2D_C_DIRICHLET_REGULARIZATION_SAMPLER", "sobol"
).strip().lower()
# Optional multi-objective cone pilot.  The hard-lifted strong residual is
# partitioned into a one-radius annulus around the holes and its complement;
# the existing exact Dirichlet-energy term is the third objective.  ``none``
# preserves the selected production protocol exactly, while ``diagnose`` uses
# the split without changing the ordinary LM step.
CONE_AWARE_MODE = os.environ.get(
    "PINNACLE_POISSON2D_C_CONE_MODE", "none"
).strip().lower()
if CONE_AWARE_MODE not in {
    "none",
    "diagnose",
    "harmonic_on_conflict",
    "harmonic_on_violation",
}:
    raise ValueError(
        "PINNACLE_POISSON2D_C_CONE_MODE must be one of "
        "'none', 'diagnose', 'harmonic_on_conflict', or "
        "'harmonic_on_violation'."
    )
CONE_NEAR_HOLE_WIDTH = env_float(
    "PINNACLE_POISSON2D_C_CONE_NEAR_HOLE_WIDTH", 0.1
)
CONE_FEASIBILITY_TOL = env_float(
    "PINNACLE_POISSON2D_C_CONE_FEASIBILITY_TOL", 1e-10
)
CONE_DIAGNOSTIC_EVERY = env_int(
    "PINNACLE_POISSON2D_C_CONE_DIAGNOSTIC_EVERY", PRINT_EVERY
)
if CONE_DIAGNOSTIC_EVERY <= 0:
    raise ValueError("PINNACLE_POISSON2D_C_CONE_DIAGNOSTIC_EVERY must be positive.")
# Hard-boundary models are admissible functions, so their Dirichlet energy is
# an independent, reference-free checkpoint criterion.  Soft-boundary
# ablations retain their historical behavior unless explicitly opted in.
PHYSICS_CHECKPOINT = env_bool("PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT", USE_HARD_BC)
PHYSICS_CHECKPOINT_POINTS = env_int("PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_POINTS", 8192)
PHYSICS_CHECKPOINT_EVERY = env_int("PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_EVERY", 25)
PHYSICS_CHECKPOINT_METRIC = os.environ.get(
    "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_METRIC", "dirichlet_energy"
).strip().lower()
_checkpoint_residual_cap_raw = os.environ.get(
    "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_MAX_RESIDUAL_MSE", ""
).strip()
PHYSICS_CHECKPOINT_MAX_RESIDUAL_MSE = (
    None
    if not _checkpoint_residual_cap_raw
    else float(_checkpoint_residual_cap_raw)
)
# The generic canonical initializer is supervised.  This PDE-only analogue
# solves the initial amplitude subproblem against Laplace residuals instead.
PHYSICS_CANONICAL_INIT = env_bool("PINNACLE_POISSON2D_C_PHYSICS_CANONICAL_INIT", USE_HARD_BC)
PHYSICS_CANONICAL_RCOND = env_float("PINNACLE_POISSON2D_C_PHYSICS_CANONICAL_RCOND", 1e-2)
SUMMARY_PATH = EXAMPLE_DIR / "poisson2d_c_summary.json"


def load_reference_cloud(*, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    ref = load_official_ref_array(REF_FILENAME)
    xy = torch.as_tensor(ref[:, :2], device=device, dtype=dtype)
    u = torch.as_tensor(ref[:, 2:3], device=device, dtype=dtype)
    return xy, u


def outer_boundary_mask(xy: torch.Tensor) -> torch.Tensor:
    atol = float(BOUNDARY_ATOL)
    x = xy[:, 0]
    y = xy[:, 1]
    x_lo, x_hi, y_lo, y_hi = BOUNDS
    return (
        torch.isclose(x, x.new_full(x.shape, float(x_lo)), atol=atol, rtol=0.0)
        | torch.isclose(x, x.new_full(x.shape, float(x_hi)), atol=atol, rtol=0.0)
        | torch.isclose(y, y.new_full(y.shape, float(y_lo)), atol=atol, rtol=0.0)
        | torch.isclose(y, y.new_full(y.shape, float(y_hi)), atol=atol, rtol=0.0)
    )


def boundary_target(xy: torch.Tensor) -> torch.Tensor:
    target = torch.full((xy.size(0), 1), float(INNER_BC_VALUE), device=xy.device, dtype=xy.dtype)
    target[outer_boundary_mask(xy)] = float(OUTER_BC_VALUE)
    return target


def near_hole_mask(
    xy: torch.Tensor,
    *,
    width: float | None = None,
) -> torch.Tensor:
    """Return the D4-invariant one-radius neighborhood of the four holes.

    Points are already outside the holes, so the condition
    ``distance(center) <= radius + width`` selects an exterior annulus.  The
    squared-distance form avoids a needless square root and gives an exhaustive,
    disjoint partition together with its complement.
    """
    xy = torch.as_tensor(xy)
    if xy.ndim != 2 or xy.size(1) != 2:
        raise ValueError("Poisson2d-C regional masks require points with shape [N,2].")
    band = float(CONE_NEAR_HOLE_WIDTH if width is None else width)
    if not math.isfinite(band) or band < 0.0:
        raise ValueError("Near-hole width must be finite and nonnegative.")
    distances_sq = []
    for center_x, center_y, radius in CIRCLES:
        dx = xy[:, 0] - float(center_x)
        dy = xy[:, 1] - float(center_y)
        distances_sq.append(dx.square() + dy.square())
    min_distance_sq = torch.stack(distances_sq, dim=1).amin(dim=1)
    outer_radius = float(CIRCLES[0][2]) + band
    return min_distance_sq <= outer_radius**2


def split_strong_objective_cloud(
    points: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | float]:
    """Partition one immutable strong cloud without changing its total mean.

    With module weights ``near_fraction`` and ``bulk_fraction``, the sum of the
    two independently mean-normalized objectives is exactly the original
    full-cloud mean.  Existing importance weights and duplicate rows retain
    their original alignment.
    """
    points = torch.as_tensor(points).detach()
    if points.ndim != 2 or points.size(1) != 2 or points.size(0) < 2:
        raise ValueError("A split strong cloud must have shape [N,2] with N >= 2.")
    near = near_hole_mask(points)
    bulk = ~near
    if not bool(near.any()) or not bool(bulk.any()):
        raise ValueError("Near-hole and bulk objectives must both contain residual rows.")
    result: dict[str, torch.Tensor | float] = {
        "near_points": points[near].clone(),
        "bulk_points": points[bulk].clone(),
        "near_fraction": float(near.sum().item()) / float(points.size(0)),
        "bulk_fraction": float(bulk.sum().item()) / float(points.size(0)),
        "near_mask": near,
    }
    if weights is not None:
        weights = torch.as_tensor(weights).detach().reshape(-1)
        if weights.numel() != points.size(0):
            raise ValueError("Strong-cloud importance weights must align with points.")
        result["near_weights"] = weights[near].clone()
        result["bulk_weights"] = weights[bulk].clone()
    else:
        result["near_weights"] = None
        result["bulk_weights"] = None
    return result


def poisson_sampler(n, Nx, dev, dt):
    return sample_box_minus_circles(
        int(n),
        bounds=BOUNDS,
        circles=CIRCLES,
        device=dev,
        dtype=dt,
    )


BC_POINTS = box_minus_circles_boundary_points(
    bounds=BOUNDS,
    circles=CIRCLES,
    n_outer_edge=N_OUTER_EDGE,
    n_per_circle=N_PER_CIRCLE,
    device=torch.device("cpu"),
    dtype=torch.float64,
)
INNER_BC_POINTS = BC_POINTS[~outer_boundary_mask(BC_POINTS)]


def _even_boundary_subset(points: torch.Tensor, count: int) -> torch.Tensor:
    if count <= 0:
        return points[:0]
    if points.size(0) == 0:
        raise ValueError("Cannot draw boundary points from an empty component.")
    indices = torch.floor(
        torch.arange(count, dtype=torch.float64) * (float(points.size(0)) / float(count))
    ).to(torch.long)
    return points.index_select(0, indices.remainder(points.size(0)))


def balanced_training_boundary_points(count: int) -> torch.Tensor:
    """Allocate half the rows to the outer box and half across the four holes."""
    count = int(count)
    outer_count = (count + 1) // 2
    inner_count = count - outer_count
    outer_size = 4 * int(N_OUTER_EDGE)
    pieces = [_even_boundary_subset(BC_POINTS[:outer_size], outer_count)]
    base, remainder = divmod(inner_count, len(CIRCLES))
    offset = outer_size
    for circle_index in range(len(CIRCLES)):
        circle_points = BC_POINTS[offset:offset + N_PER_CIRCLE]
        pieces.append(_even_boundary_subset(circle_points, base + int(circle_index < remainder)))
        offset += N_PER_CIRCLE
    return torch.cat(pieces, dim=0)


TRAIN_BC_POINTS = balanced_training_boundary_points(N_BC)


def _van_der_corput_base2(count: int) -> np.ndarray:
    """Return the released DeepXDE/skopt base-2 sequence for indices 1..N."""
    values = np.empty(int(count), dtype=np.float64)
    for pos, index in enumerate(range(1, int(count) + 1)):
        value = 0.0
        factor = 0.5
        integer = int(index)
        while integer:
            value += factor * (integer & 1)
            integer >>= 1
            factor *= 0.5
        values[pos] = value
    return values


def _paper_hammersley_2d(count: int) -> np.ndarray:
    count = int(count)
    first = _van_der_corput_base2(count)
    second = np.arange(1, count + 1, dtype=np.float64) / float(count + 1)
    return np.stack((first, second), axis=1).astype(np.float32)


def _paper_rectangle_boundary(count: int) -> np.ndarray:
    u = _van_der_corput_base2(int(count) + 2)
    u = u[~np.isclose(u, 0.25)]
    u = u[~np.isclose(u, 0.75)][: int(count)] * 4.0
    points = []
    for value in u:
        if value < 1.0:
            points.append([-0.5 + value, -0.5])
        elif value < 2.0:
            points.append([0.5, -0.5 + value - 1.0])
        elif value < 3.0:
            points.append([0.5 - value + 2.0, 0.5])
        else:
            points.append([-0.5, 0.5 - value + 3.0])
    return np.asarray(points, dtype=np.float32)


def _paper_disk_boundary(circle, count: int) -> np.ndarray:
    center_x, center_y, radius = (float(value) for value in circle)
    unit = _van_der_corput_base2(int(count)).astype(np.float32)
    theta = 2.0 * np.pi * unit
    points = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    center = np.asarray([center_x, center_y], dtype=np.float32)
    # PINNacle pins NumPy 1.26, where its np.float64 scalar radius does not
    # promote this float32 array expression.  NumPy 2 changed scalar promotion;
    # the explicit cast preserves the released float32 coordinates everywhere.
    return np.float32(radius) * points.astype(np.float32) + center


def _paper_inside_disk(points: np.ndarray, circle) -> np.ndarray:
    center_x, center_y, radius = (float(value) for value in circle)
    center = np.asarray([center_x, center_y], dtype=np.float32)
    return np.linalg.norm(points - center, axis=-1) <= np.float32(radius)


def _paper_nested_inside(points: np.ndarray, level: int) -> np.ndarray:
    inside = np.logical_and(
        np.all(points >= np.float32(-0.5), axis=-1),
        np.all(points <= np.float32(0.5), axis=-1),
    )
    for circle in CIRCLES[: int(level)]:
        inside &= ~_paper_inside_disk(points, circle)
    return inside


def _paper_csg_domain_points(count: int, level: int) -> np.ndarray:
    count = int(count)
    level = int(level)
    if level == 0:
        return (_paper_hammersley_2d(count) - np.float32(0.5)).astype(np.float32)
    output = np.empty((count, 2), dtype=np.float32)
    filled = 0
    circle = CIRCLES[level - 1]
    while filled < count:
        trial = _paper_csg_domain_points(count, level - 1)
        trial = trial[~_paper_inside_disk(trial, circle)]
        trial = trial[: count - filled]
        output[filled : filled + len(trial)] = trial
        filled += len(trial)
    return output


def _paper_csg_boundary_points(
    count: int,
    level: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    count = int(count)
    level = int(level)
    if level == 0:
        return _paper_rectangle_boundary(count)
    output = np.empty((count, 2), dtype=np.float32)
    filled = 0
    circle = CIRCLES[level - 1]
    while filled < count:
        prior = _paper_csg_boundary_points(count, level - 1, rng)
        prior = prior[~_paper_inside_disk(prior, circle)]
        disk = _paper_disk_boundary(circle, count)
        disk = disk[_paper_nested_inside(disk, level - 1)]
        trial = rng.permutation(np.concatenate((prior, disk), axis=0))
        trial = trial[: count - filled]
        output[filled : filled + len(trial)] = trial
        filled += len(trial)
    return output


def _raw_array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()[:16]


def paper_csg_training_clouds(
    *,
    seed: int | None = None,
    domain_count: int = 8192,
    boundary_count: int = 2048,
) -> dict[str, object]:
    """Reproduce HARMONIC's released nested-CSG Hammersley training clouds.

    DeepXDE evaluates the PDE on both its nominal domain and boundary samples,
    while filtering the same boundary cloud into two independently normalized
    Dirichlet losses.  A local legacy NumPy RNG preserves the released nested
    CSG permutations without changing NestyNet's global random stream.
    """
    seed = int(SEED if seed is None else seed)
    domain_count = int(domain_count)
    boundary_count = int(boundary_count)
    if domain_count <= 0 or boundary_count <= 0:
        raise ValueError("Paper-CSG domain and boundary counts must be positive.")
    domain_np = _paper_csg_domain_points(domain_count, len(CIRCLES))
    boundary_np = _paper_csg_boundary_points(
        boundary_count,
        len(CIRCLES),
        np.random.RandomState(seed),
    )
    pde_np = np.vstack((boundary_np, domain_np)).astype(np.float32, copy=False)
    outer_np = boundary_np[
        np.isclose(boundary_np[:, 0], -0.5)
        | np.isclose(boundary_np[:, 0], 0.5)
        | np.isclose(boundary_np[:, 1], -0.5)
        | np.isclose(boundary_np[:, 1], 0.5)
    ]
    inner_np = boundary_np[~(
        np.isclose(boundary_np[:, 0], -0.5)
        | np.isclose(boundary_np[:, 0], 0.5)
        | np.isclose(boundary_np[:, 1], -0.5)
        | np.isclose(boundary_np[:, 1], 0.5)
    )]
    if len(outer_np) == 0 or len(inner_np) == 0:
        raise RuntimeError("Paper-CSG sampling did not produce both boundary objectives.")
    packed_boundary_np = np.vstack((outer_np, inner_np)).astype(np.float32, copy=False)
    centers = np.asarray([[cx, cy] for cx, cy, _radius in CIRCLES], dtype=np.float64)
    circle_assignment = np.square(
        inner_np.astype(np.float64)[:, None, :] - centers[None, :, :]
    ).sum(axis=-1).argmin(axis=1)
    per_circle_counts = [
        int(np.count_nonzero(circle_assignment == index))
        for index in range(len(CIRCLES))
    ]
    return {
        "pde_points": torch.as_tensor(pde_np, device=device, dtype=dtype),
        "domain_points": torch.as_tensor(domain_np, device=device, dtype=dtype),
        "boundary_points": torch.as_tensor(boundary_np, device=device, dtype=dtype),
        "packed_boundary_points": torch.as_tensor(
            packed_boundary_np, device=device, dtype=dtype
        ),
        "outer_points": torch.as_tensor(outer_np, device=device, dtype=dtype),
        "inner_points": torch.as_tensor(inner_np, device=device, dtype=dtype),
        "metadata": {
            "mode": "paper_csg",
            "numeric_contract": "PINNacle NumPy-1.26 float32 sampler",
            "seed": seed,
            "nominal_domain_count": domain_count,
            "boundary_count": boundary_count,
            "pde_count": int(len(pde_np)),
            "outer_count": int(len(outer_np)),
            "inner_count": int(len(inner_np)),
            "per_circle_counts": per_circle_counts,
            "domain_raw_float32_hash": _raw_array_hash(domain_np),
            "boundary_raw_float32_hash": _raw_array_hash(boundary_np),
            "pde_raw_float32_hash": _raw_array_hash(pde_np),
            "outer_raw_float32_hash": _raw_array_hash(outer_np),
            "inner_raw_float32_hash": _raw_array_hash(inner_np),
        },
    }


def phase_shifted_boundary_components(
    *,
    outer_count: int,
    inner_count: int,
    phase: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct balanced, D4-compatible boundary grids with a fractional shift."""
    outer_count = int(outer_count)
    inner_count = int(inner_count)
    phase = float(phase)
    if outer_count < 4 or inner_count < len(CIRCLES):
        raise ValueError("Soft boundary grids need at least one point per component.")
    if not math.isfinite(phase):
        raise ValueError("Boundary-grid phase must be finite.")

    outer_parts = []
    outer_base, outer_remainder = divmod(outer_count, 4)
    for edge in range(4):
        count = outer_base + int(edge < outer_remainder)
        coordinate = (
            torch.arange(count, dtype=torch.float64) + phase
        ).remainder(count) / float(count)
        coordinate = coordinate - 0.5
        if edge == 0:
            part = torch.stack((coordinate, torch.full_like(coordinate, -0.5)), dim=1)
        elif edge == 1:
            part = torch.stack((torch.full_like(coordinate, 0.5), coordinate), dim=1)
        elif edge == 2:
            part = torch.stack((-coordinate, torch.full_like(coordinate, 0.5)), dim=1)
        else:
            part = torch.stack((torch.full_like(coordinate, -0.5), -coordinate), dim=1)
        outer_parts.append(part)

    inner_parts = []
    inner_base, inner_remainder = divmod(inner_count, len(CIRCLES))
    for circle_index, (center_x, center_y, radius) in enumerate(CIRCLES):
        count = inner_base + int(circle_index < inner_remainder)
        theta = 2.0 * math.pi * (
            (torch.arange(count, dtype=torch.float64) + phase).remainder(count)
            / float(count)
        )
        inner_parts.append(
            torch.stack(
                (
                    float(center_x) + float(radius) * torch.cos(theta),
                    float(center_y) + float(radius) * torch.sin(theta),
                ),
                dim=1,
            )
        )
    return (
        torch.cat(outer_parts, dim=0).to(device=device, dtype=dtype),
        torch.cat(inner_parts, dim=0).to(device=device, dtype=dtype),
    )


def balanced_soft_training_clouds(
    *,
    domain_count: int = 8192,
    boundary_count: int = 2048,
    domain_stream: int = 80_000,
) -> dict[str, object]:
    """Balanced-boundary sensitivity cloud for the three soft objectives."""
    boundary_count = int(boundary_count)
    outer_count = boundary_count // 2
    inner_count = boundary_count - outer_count
    domain_points = seeded_domain_points(
        int(domain_count),
        stream=int(domain_stream),
        sampler="sobol",
    )
    outer_points, inner_points = phase_shifted_boundary_components(
        outer_count=outer_count,
        inner_count=inner_count,
        phase=0.0,
    )
    boundary_points = torch.cat((outer_points, inner_points), dim=0)
    pde_points = torch.cat((boundary_points, domain_points), dim=0)
    return {
        "pde_points": pde_points,
        "domain_points": domain_points,
        "boundary_points": boundary_points,
        "packed_boundary_points": boundary_points,
        "outer_points": outer_points,
        "inner_points": inner_points,
        "metadata": {
            "mode": "balanced",
            "seed": int(SEED),
            "nominal_domain_count": int(domain_points.size(0)),
            "boundary_count": int(boundary_points.size(0)),
            "pde_count": int(pde_points.size(0)),
            "outer_count": int(outer_points.size(0)),
            "inner_count": int(inner_points.size(0)),
            "domain_hash": _point_set_hash(domain_points),
            "boundary_hash": _point_set_hash(boundary_points),
            "pde_hash": _point_set_hash(pde_points),
            "outer_hash": _point_set_hash(outer_points),
            "inner_hash": _point_set_hash(inner_points),
        },
    }


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    2,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)
seg_adapt = nestynet.adaptors.SegmentedAdaptor(
    model,
    segments=torch.arange(NUM_SEGMENTS, device=device),
)
if USE_HARD_BC and HARD_BC_ZERO_CORRECTION_INIT:
    with torch.no_grad():
        amplitude = getattr(seg_adapt.base_model, "a_fit", None)
        if amplitude is None:
            raise RuntimeError("Hard-boundary zero-correction initialization requires trainable amplitudes.")
        amplitude.zero_()


class Poisson2DClassicStarter(nestynet.adaptors.LinearJetPDESegmentedAdaptor):
    def __init__(
        self,
        kernel,
        *,
        collocation_points=None,
        collocation_weights=None,
        **kw,
    ):
        super().__init__(kernel, **kw)
        self.use_hard_bc = bool(USE_HARD_BC)
        self.static_points = bool(STATIC_POINTS)
        self._static_points_ready = False
        self._explicit_collocation_points = None
        self._explicit_collocation_weights = None
        self._hard_geometry_x = None
        self._hard_geometry = None
        if collocation_points is not None:
            points = torch.as_tensor(collocation_points, dtype=self.dtype).detach().clone()
            if points.ndim != 2 or points.size(1) != 2 or points.size(0) == 0:
                raise ValueError(
                    "Poisson2d-C explicit collocation points must have shape [N,2] with N > 0."
                )
            self._explicit_collocation_points = points
            self.n_collocation = int(points.size(0))
        if collocation_weights is not None:
            if self._explicit_collocation_points is None:
                raise ValueError("Importance weights require explicit collocation points.")
            if not USE_HARD_BC:
                raise ValueError("Importance-weighted Poisson training requires hard boundary mode.")
            weights = torch.as_tensor(collocation_weights, dtype=self.dtype).reshape(-1)
            if weights.numel() != self.n_collocation:
                raise ValueError(
                    f"Poisson2d-C has {weights.numel()} importance weights for "
                    f"{self.n_collocation} collocation points."
                )
            if not bool(torch.isfinite(weights).all()) or bool((weights <= 0).any()):
                raise ValueError("Poisson2d-C importance weights must be finite and positive.")
            self._explicit_collocation_weights = weights.detach().clone()

    def prepare_epoch(self, epoch: int, *, device):
        if self.static_points and self._static_points_ready:
            return False
        if self._explicit_collocation_points is not None:
            self._ensure_global_map()
            self._x = self._explicit_collocation_points.to(device=device, dtype=self.dtype).clone()
            if self.bc_weight > 0.0 and self.n_bc > 0:
                if self.bc_points is None:
                    raise ValueError(
                        "Explicit 2D Poisson collocation requires explicit boundary points."
                    )
                boundary = torch.as_tensor(
                    self.bc_points,
                    device=device,
                    dtype=self.dtype,
                )
                if boundary.ndim == 1:
                    boundary = boundary[:, None]
                repeats = max(1, (self.n_bc + len(boundary) - 1) // len(boundary))
                self._xbc = boundary.repeat(repeats, 1)[: self.n_bc].clone()
            else:
                self._xbc = None
            self._hard_geometry_x = None
            self._hard_geometry = None
            self._static_points_ready = True
            return True
        changed = super().prepare_epoch(epoch, device=device)
        if self.static_points:
            self._static_points_ready = True
        return changed

    def _hard_geometry_for(self, x):
        if self._hard_geometry_x is not x:
            self._hard_geometry_x = x
            self._hard_geometry = hard_bc_geometry_coeffs(x)
        return self._hard_geometry

    def linear_jet_coefficients(self, x):
        if not self.use_hard_bc:
            return nestynet.adaptors.LinearJetCoefficients(A2=1.0)
        geom = self._hard_geometry_for(x)
        eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype).view(1, 1, x.size(1), x.size(1))
        return nestynet.adaptors.LinearJetCoefficients(
            a0=geom["lap_phi"],
            a1=2.0 * geom["grad_phi"],
            A2=geom["phi"].view(x.size(0), 1, 1, 1) * eye,
            forcing=-geom["lap_g"],
        )

    def build_cache(self, data=None, segments=None, **kw):
        cache = super().build_cache(data=data, segments=segments, **kw)
        if self._explicit_collocation_weights is not None:
            weights = self._explicit_collocation_weights.to(
                device=cache["r"].device,
                dtype=cache["r"].real.dtype,
            )
            if weights.numel() != int(cache["n_pde"]):
                raise RuntimeError(
                    "Poisson2d-C importance weights no longer align with PDE residual rows."
                )
            cache["importance_weights"] = weights
        return cache

    def bc_target(self, x_bc):
        return boundary_target(x_bc)

    def residual_row_jacobian(self, cache) -> torch.Tensor:
        """Dense optimizer-order residual rows for reference-free linear starts."""
        return self._combined_row_jacobian(cache)


def poisson_factory(
    _optim,
    *,
    collocation_points=None,
    collocation_weights=None,
    module_weight: float = 1.0,
    cone_objective: bool = False,
    cone_label: str = "strong",
):
    n_bc = 0 if USE_HARD_BC else N_BC
    provider = Poisson2DClassicStarter(
        seg_adapt,
        n_collocation=N_COLLOCATION,
        n_bc=n_bc,
        bc_points=None if USE_HARD_BC else TRAIN_BC_POINTS,
        pde_weight=PDE_WEIGHT,
        bc_weight=0.0 if USE_HARD_BC else BC_WEIGHT,
        sampler=poisson_sampler,
        dtype=dtype,
        collocation_points=collocation_points,
        collocation_weights=collocation_weights,
    ).to(device)
    residual_module = nestynet.optimizer.ResidualsModule(
        providers=[provider],
        dataloader=None,
        device=device,
        weight=float(module_weight),
    )
    residual_module.cone_objective = bool(cone_objective)
    residual_module.cone_label = str(cone_label)
    return residual_module


class PoissonSoftGroupedProvider:
    """One independently normalized row group of a shared soft Poisson cache."""

    def __init__(
        self,
        base_provider: Poisson2DClassicStarter,
        group_name: str,
        *,
        outer_rows: int,
        epoch_state: dict[str, int | None],
    ):
        self.base_provider = base_provider
        self.group_name = str(group_name)
        self.outer_rows = int(outer_rows)
        self._epoch_state = epoch_state
        self.base_model = base_provider.base_model
        self.model = getattr(base_provider, "model", None)
        self.Kern = base_provider.Kern
        self.uses_dataloader = bool(getattr(base_provider, "uses_dataloader", False))
        self.skip_jac_sanity = True
        self._params_relocated_to_owner = bool(
            getattr(base_provider, "_params_relocated_to_owner", False)
        )

    def __getattr__(self, name):
        return getattr(self.base_provider, name)

    def parameters(self, *args, **kwargs):
        return self.base_provider.parameters(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        return self.base_provider.named_parameters(*args, **kwargs)

    def base_models(self):
        return [self.base_model]

    def requests_primary(self, base_model):
        fn = getattr(self.base_provider, "requests_primary", None)
        return bool(fn(base_model)) if callable(fn) else False

    def output_major(self, base_model):
        fn = getattr(self.base_provider, "output_major", None)
        return bool(fn(base_model)) if callable(fn) else False

    def num_parameters(self):
        return int(self.base_provider.num_parameters())

    def _param_device(self):
        return self.base_provider._param_device()

    def prepare_epoch(self, epoch: int, *, device):
        if self._epoch_state.get("epoch") == int(epoch):
            return False
        changed = self.base_provider.prepare_epoch(epoch, device=device)
        self._epoch_state["epoch"] = int(epoch)
        return bool(changed)

    def pre_block(self, *args, **kwargs):
        fn = getattr(self.base_provider, "pre_block", None)
        return fn(*args, **kwargs) if callable(fn) else None

    def blocks(self, *args, **kwargs):
        for block in self.base_provider.blocks(*args, **kwargs):
            if isinstance(block, dict):
                grouped = dict(block)
                grouped["owner"] = id(self)
                yield grouped
                continue
            yield {
                "segments": getattr(block, "segments", None),
                "global_map": getattr(block, "global_map", None),
                "analytic_map": getattr(block, "analytic_map", None),
                "dimension_map": getattr(block, "dimension_map", None),
                "param_mask": getattr(block, "param_mask", None),
                "linear_mask": getattr(block, "linear_mask", None),
                "owner": id(self),
                "weight": float(getattr(block, "weight", 1.0) or 1.0),
            }

    def _group_bounds(self, cache: dict[str, object]) -> tuple[int, int]:
        n_pde = int(cache.get("n_pde", 0) or 0)
        n_bc = int(cache.get("n_bc", 0) or 0)
        if not 0 < self.outer_rows < n_bc:
            raise RuntimeError(
                f"Soft Poisson boundary partition has outer={self.outer_rows}, total={n_bc}."
            )
        if self.group_name == "pde":
            return 0, n_pde
        if self.group_name == "outer_boundary":
            return n_pde, n_pde + self.outer_rows
        if self.group_name == "inner_boundary":
            return n_pde + self.outer_rows, n_pde + n_bc
        raise ValueError(f"Unsupported soft Poisson group {self.group_name!r}.")

    def build_cache(self, data=None, segments=None, **kwargs):
        cache = dict(
            self.base_provider.build_cache(data, segments=segments, **kwargs)
        )
        start, stop = self._group_bounds(cache)
        cache["group_name"] = self.group_name
        cache["group_start"] = int(start)
        cache["group_stop"] = int(stop)
        cache["group_n_rows"] = int(stop - start)
        cache["r_group"] = cache["r"].reshape(-1)[start:stop]
        return cache

    def residuals(self, cache, data=None, track_grad=False):
        residual = cache["r_group"]
        return residual if track_grad else residual.detach()

    def residuals_lm(self, _p_unused, _model_unused, data, track_grad=False):
        cache = self.build_cache(data)
        return self.residuals(cache, data, track_grad=track_grad)

    @staticmethod
    def _apply_row_weight(cache, values: torch.Tensor) -> torch.Tensor:
        row_weight = cache.get("row_weight", None)
        scalar = cache.get("row_weight_scalar", None)
        if row_weight is not None:
            row_weight = torch.as_tensor(
                row_weight,
                device=values.device,
                dtype=values.real.dtype,
            )
            if values.ndim > 1 and row_weight.ndim == 1:
                row_weight = row_weight.unsqueeze(-1)
            return row_weight * values
        if scalar is not None:
            return float(scalar) * values
        return values

    def residual_row_jacobian(self, cache, out_dim=None) -> torch.Tensor:
        rows = self.base_provider.residual_row_jacobian(cache)
        start = int(cache["group_start"])
        stop = int(cache["group_stop"])
        return rows.reshape(int(cache["r"].numel()), -1)[start:stop].contiguous()

    def jacobian(self, cache, out_dim=None) -> torch.Tensor:
        return self.residual_row_jacobian(cache, out_dim=out_dim)

    def vjp(self, cache, cotangent, out_dim=None, **kwargs):
        flat = cotangent.reshape(-1)
        start = int(cache["group_start"])
        stop = int(cache["group_stop"])
        full = torch.zeros(
            int(cache["r"].numel()),
            device=flat.device,
            dtype=flat.dtype,
        )
        full[start:stop] = flat
        return self.base_provider.vjp(cache, full, out_dim=out_dim, **kwargs)

    def jvp(self, cache, direction, out_dim=None, **kwargs):
        full = self.base_provider.jvp(cache, direction, out_dim=out_dim, **kwargs)
        start = int(cache["group_start"])
        stop = int(cache["group_stop"])
        return full.reshape(-1)[start:stop]

    def diag(self, cache, out_dim=None, **kwargs):
        rows = self.residual_row_jacobian(cache, out_dim=out_dim)
        weighted = self._apply_row_weight(cache, rows)
        return (rows.conj() * weighted).real.sum(dim=0).contiguous()

    def dense(self, cache, out_dim=None, **kwargs):
        rows = self.residual_row_jacobian(cache, out_dim=out_dim)
        weighted = self._apply_row_weight(cache, rows)
        return rows.mH.matmul(weighted).contiguous()

    def normal_equations(self, cache, rhs, out_dim=None):
        gradient = self.vjp(cache, rhs, out_dim=out_dim)
        return (
            gradient,
            self.dense(cache, out_dim=out_dim),
            self.diag(cache, out_dim=out_dim),
        )


def _soft_group_provider_state(
    optimizer,
    *,
    pde_points: torch.Tensor,
    packed_boundary_points: torch.Tensor,
    outer_rows: int,
) -> dict[str, object]:
    state = getattr(optimizer, "_poisson_soft_group_provider_state", None)
    if state is not None:
        return state
    epoch_state: dict[str, int | None] = {"epoch": None}
    shared_provider = Poisson2DClassicStarter(
        seg_adapt,
        n_collocation=int(pde_points.size(0)),
        n_bc=int(packed_boundary_points.size(0)),
        bc_points=packed_boundary_points,
        pde_weight=1.0,
        bc_weight=1.0,
        sampler=poisson_sampler,
        dtype=dtype,
        collocation_points=pde_points,
    ).to(device)
    providers = {
        label: PoissonSoftGroupedProvider(
            shared_provider,
            label,
            outer_rows=int(outer_rows),
            epoch_state=epoch_state,
        )
        for label in ("pde", "outer_boundary", "inner_boundary")
    }
    state = {
        "shared_provider": shared_provider,
        "providers": providers,
        "epoch_state": epoch_state,
    }
    setattr(optimizer, "_poisson_soft_group_provider_state", state)
    return state


def soft_three_objective_factories(clouds: dict[str, object]):
    """Return equal-mean PDE/outer/inner factories for the soft formulation."""
    if USE_HARD_BC:
        raise ValueError("Soft three-objective factories require hard boundary mode off.")
    pde_points = torch.as_tensor(clouds["pde_points"], device=device, dtype=dtype)
    packed_boundary = torch.as_tensor(
        clouds["packed_boundary_points"], device=device, dtype=dtype
    )
    outer_rows = int(torch.as_tensor(clouds["outer_points"]).size(0))

    def make_factory(label: str):
        def factory(optimizer):
            state = _soft_group_provider_state(
                optimizer,
                pde_points=pde_points,
                packed_boundary_points=packed_boundary,
                outer_rows=outer_rows,
            )
            module = nestynet.optimizer.ResidualsModule(
                providers=[state["providers"][label]],
                dataloader=None,
                device=device,
                weight=1.0,
                normalization="mean",
            )
            module.cone_objective = True
            module.cone_label = label
            return module

        return factory

    return [
        make_factory("pde"),
        make_factory("outer_boundary"),
        make_factory("inner_boundary"),
    ]


class HardDirichletEnergyAxisStarter(Poisson2DClassicStarter):
    """One Cartesian component of ``grad(g + phi*N)``.

    A pair of these providers minimizes the Dirichlet energy using only first
    input derivatives.  Explicit shared collocation points are required so the
    two Cartesian components discretize the same quadrature cloud.
    """

    def __init__(self, kernel, *, axis: int, collocation_points, **kw):
        if not USE_HARD_BC:
            raise ValueError("Dirichlet-energy training requires hard boundary mode.")
        if collocation_points is None:
            raise ValueError("Dirichlet-energy providers require explicit collocation points.")
        self.axis = int(axis)
        if self.axis not in (0, 1):
            raise ValueError(f"Poisson2d-C gradient axis must be 0 or 1, got {axis}.")
        super().__init__(kernel, collocation_points=collocation_points, **kw)

    def linear_jet_coefficients(self, x):
        geom = self._hard_geometry_for(x)
        a1 = x.new_zeros(x.size(0), 1, x.size(1))
        a1[:, 0, self.axis] = geom["phi"][:, 0]
        return nestynet.adaptors.LinearJetCoefficients(
            a0=geom["grad_phi"][:, :, self.axis],
            a1=a1,
            forcing=-geom["grad_g"][:, :, self.axis],
        )


def dirichlet_energy_factory(
    _optim,
    *,
    collocation_points,
    module_weight: float = 1.0,
    cone_objective: bool = False,
    cone_label: str = "dirichlet_energy",
):
    """Return the two-axis, first-derivative variational objective."""
    module_weight = float(module_weight)
    if not math.isfinite(module_weight) or module_weight < 0.0:
        raise ValueError("Dirichlet-energy module weight must be finite and nonnegative.")
    providers = [
        HardDirichletEnergyAxisStarter(
            seg_adapt,
            axis=axis,
            collocation_points=collocation_points,
            n_collocation=int(collocation_points.size(0)),
            n_bc=0,
            pde_weight=1.0,
            bc_weight=0.0,
            sampler=poisson_sampler,
            dtype=dtype,
        ).to(device)
        for axis in range(2)
    ]
    residual_module = nestynet.optimizer.ResidualsModule(
        providers=providers,
        dataloader=None,
        device=device,
        weight=module_weight,
    )
    residual_module.cone_objective = bool(cone_objective)
    residual_module.cone_label = str(cone_label)
    return residual_module


def outer_zero_level(xy: torch.Tensor) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    x_lo, x_hi, y_lo, y_hi = BOUNDS
    return (x - float(x_lo)) * (float(x_hi) - x) * (y - float(y_lo)) * (float(y_hi) - y)


def circle_zero_levels(xy: torch.Tensor) -> torch.Tensor:
    """Smooth distance-like levels, positive in the perforated domain."""
    levels = []
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    for center_x, center_y, radius in CIRCLES:
        radius = float(radius)
        levels.append(
            ((x - float(center_x)).square() + (y - float(center_y)).square() - radius**2)
            / (2.0 * radius)
        )
    return torch.cat(levels, dim=1)


def hard_bc_lifting_values(xy: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return ``g`` and ``phi`` for ``u = g + phi*N`` on all boundary components.

    The parallel-sum inner level ``P/S`` is zero on any circle without the
    severe scale collapse of a raw four-factor product.  With ``a=kappa*q0``,

        g = P / (P + a*S),     phi = scale*a*P / (P + a*S).

    Hence ``(g,phi)=(1,0)`` on the outer box and ``(0,0)`` on every hole.
    """
    levels = circle_zero_levels(xy)
    product = levels.prod(dim=1, keepdim=True)
    leave_one_out = []
    for index in range(levels.size(1)):
        keep = [other for other in range(levels.size(1)) if other != index]
        leave_one_out.append(levels[:, keep].prod(dim=1, keepdim=True))
    sum_leave_one_out = torch.stack(leave_one_out, dim=0).sum(dim=0)
    outer = outer_zero_level(xy)
    outer_scaled = float(HARD_BC_BLEND_SCALE) * outer
    denominator = product + outer_scaled * sum_leave_one_out
    tiny = torch.finfo(xy.dtype).tiny
    if bool((denominator.abs() <= tiny).any()):
        raise RuntimeError("Hard-boundary lifting denominator vanished; input is outside the valid domain.")
    g = product / denominator
    phi = float(HARD_BC_BARRIER_SCALE) * outer_scaled * product / denominator
    return {
        "g": g,
        "phi": phi,
        "outer_level": outer,
        "circle_levels": levels,
        "denominator": denominator,
    }


def _gradient_and_laplacian(field: torch.Tensor, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gradient = torch.autograd.grad(field.sum(), xy, create_graph=True, retain_graph=True)[0]
    laplacian = torch.zeros(xy.size(0), 1, device=xy.device, dtype=xy.dtype)
    for axis in range(xy.size(1)):
        second = torch.autograd.grad(
            gradient[:, axis].sum(),
            xy,
            create_graph=False,
            retain_graph=True,
        )[0][:, axis:axis + 1]
        laplacian = laplacian + second
    return gradient, laplacian


def hard_bc_geometry_coeffs(xy: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.enable_grad():
        xg = xy.detach().clone().requires_grad_(True)
        values = hard_bc_lifting_values(xg)
        grad_g, lap_g = _gradient_and_laplacian(values["g"], xg)
        grad_phi, lap_phi = _gradient_and_laplacian(values["phi"], xg)
        return {
            "g": values["g"].detach(),
            "grad_g": grad_g.detach().unsqueeze(1),
            "lap_g": lap_g.detach(),
            "phi": values["phi"].detach(),
            "grad_phi": grad_phi.detach().unsqueeze(1),
            "lap_phi": lap_phi.detach(),
        }


def transformed_solution(xy: torch.Tensor, raw_u: torch.Tensor) -> torch.Tensor:
    if not USE_HARD_BC:
        return raw_u
    values = hard_bc_lifting_values(xy)
    return values["g"] + values["phi"] * raw_u


def d4_orbit(xy: torch.Tensor) -> torch.Tensor:
    """Expand seed points into contiguous eight-point square-symmetry orbits."""
    if xy.ndim != 2 or xy.size(1) != 2:
        raise ValueError(f"D4 seeds must have shape [N,2], got {tuple(xy.shape)}")
    x = xy[:, 0]
    y = xy[:, 1]
    transforms = torch.stack(
        (
            torch.stack((x, y), dim=1),
            torch.stack((-x, y), dim=1),
            torch.stack((x, -y), dim=1),
            torch.stack((-x, -y), dim=1),
            torch.stack((y, x), dim=1),
            torch.stack((-y, x), dim=1),
            torch.stack((y, -x), dim=1),
            torch.stack((-y, -x), dim=1),
        ),
        dim=1,
    )
    return transforms.reshape(-1, 2)


def seeded_domain_points(
    count: int,
    *,
    stream: int,
    sampler: str | None = None,
) -> torch.Tensor:
    """Sample a deterministic domain cloud without advancing global RNG state."""
    count = int(count)
    if count <= 0:
        raise ValueError(f"Point count must be positive, got {count}.")
    seed = int(SEED) * 1_000_003 + int(stream)
    sampler = PINNED_SAMPLER if sampler is None else str(sampler).strip().lower()
    if sampler == "random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        points = sample_box_minus_circles(
            count,
            bounds=BOUNDS,
            circles=CIRCLES,
            device=torch.device("cpu"),
            dtype=torch.float64,
            generator=generator,
        )
    elif sampler == "sobol":
        engine = torch.quasirandom.SobolEngine(
            dimension=2,
            scramble=True,
            seed=seed % (2**31 - 1),
        )
        pieces = []
        kept = 0
        x_lo, x_hi, y_lo, y_hi = BOUNDS
        while kept < count:
            unit = engine.draw(max(256, 2 * (count - kept))).to(torch.float64)
            trial = unit.clone()
            trial[:, 0] = float(x_lo) + (float(x_hi) - float(x_lo)) * unit[:, 0]
            trial[:, 1] = float(y_lo) + (float(y_hi) - float(y_lo)) * unit[:, 1]
            trial = trial[outside_circles_mask(trial, CIRCLES)]
            take = min(count - kept, int(trial.size(0)))
            pieces.append(trial[:take])
            kept += take
        points = torch.cat(pieces, dim=0)
    else:
        raise ValueError(
            f"Unknown Poisson2d-C domain sampler {sampler!r}; "
            "expected 'sobol' or 'random'."
        )
    return points.to(device=device, dtype=dtype)


def seeded_d4_domain_points(
    count: int,
    *,
    stream: int,
    sampler: str | None = None,
) -> torch.Tensor:
    """Sample a deterministic, RNG-isolated, D4-closed cloud in the domain."""
    count = int(count)
    if count <= 0 or count % 8 != 0:
        raise ValueError(f"D4 point count must be a positive multiple of 8, got {count}.")
    return d4_orbit(
        seeded_domain_points(count // 8, stream=stream, sampler=sampler)
    )


def hard_solution_jet(
    xy: torch.Tensor,
    *,
    geometry: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the hard-lifted value, gradient, and Laplacian."""
    if not USE_HARD_BC:
        raise RuntimeError("hard_solution_jet requires hard boundary mode.")
    geom = hard_bc_geometry_coeffs(xy) if geometry is None else geometry
    y_zero = torch.zeros(xy.size(0), 1, device=xy.device, dtype=xy.dtype)
    with torch.no_grad():
        model_cache = seg_adapt.build_cache((xy, y_zero))
        raw = model_cache["f"]
        grad_raw = seg_adapt.grad(model_cache)
        lap_raw = seg_adapt.base_model.grad_grad_trace_from_cache(model_cache)
        value = geom["g"] + geom["phi"] * raw
        gradient = (
            geom["grad_g"]
            + geom["phi"].unsqueeze(-1) * grad_raw
            + geom["grad_phi"] * raw.unsqueeze(-1)
        )
        laplacian = (
            geom["lap_g"]
            + geom["phi"] * lap_raw
            + 2.0 * (geom["grad_phi"] * grad_raw).sum(-1)
            + geom["lap_phi"] * raw
        )
    return {
        "value": value.detach(),
        "gradient": gradient.detach(),
        "laplacian": laplacian.detach(),
        "raw": raw.detach(),
    }


class PhysicsValidationScore:
    __slots__ = (
        "dirichlet_energy",
        "residual_mse",
        "residual_mean_abs",
        "residual_p95_abs",
        "residual_max_abs",
        "near_hole_residual_mse",
        "bulk_residual_mse",
        "near_hole_count",
        "bulk_count",
    )

    def __init__(
        self,
        *,
        dirichlet_energy: float,
        residual_mse: float,
        residual_mean_abs: float,
        residual_p95_abs: float,
        residual_max_abs: float,
        near_hole_residual_mse: float = float("nan"),
        bulk_residual_mse: float = float("nan"),
        near_hole_count: int = 0,
        bulk_count: int = 0,
    ):
        self.dirichlet_energy = float(dirichlet_energy)
        self.residual_mse = float(residual_mse)
        self.residual_mean_abs = float(residual_mean_abs)
        self.residual_p95_abs = float(residual_p95_abs)
        self.residual_max_abs = float(residual_max_abs)
        self.near_hole_residual_mse = float(near_hole_residual_mse)
        self.bulk_residual_mse = float(bulk_residual_mse)
        self.near_hole_count = int(near_hole_count)
        self.bulk_count = int(bulk_count)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "dirichlet_energy": self.dirichlet_energy,
            "residual_mse": self.residual_mse,
            "residual_mean_abs": self.residual_mean_abs,
            "residual_p95_abs": self.residual_p95_abs,
            "residual_max_abs": self.residual_max_abs,
            "near_hole_residual_mse": self.near_hole_residual_mse,
            "bulk_residual_mse": self.bulk_residual_mse,
            "near_hole_count": self.near_hole_count,
            "bulk_count": self.bulk_count,
        }


class FixedPhysicsMonitor:
    """Reference-free scores on a fixed cloud excluded from training."""

    def __init__(self, points: torch.Tensor, *, batch_size: int):
        self.points = torch.as_tensor(points, device=device, dtype=dtype).detach().clone()
        self.batch_size = max(1, int(batch_size))
        self.near_hole = near_hole_mask(self.points)
        if not bool(self.near_hole.any()) or bool(self.near_hole.all()):
            raise ValueError(
                "A Poisson physics monitor must contain both near-hole and bulk points."
            )
        self.geometry = hard_bc_geometry_coeffs(self.points)

    def evaluate(self) -> PhysicsValidationScore:
        energies = []
        residuals = []
        for start in range(0, self.points.size(0), self.batch_size):
            stop = min(self.points.size(0), start + self.batch_size)
            geometry = {name: value[start:stop] for name, value in self.geometry.items()}
            jet = hard_solution_jet(self.points[start:stop], geometry=geometry)
            energies.append(0.5 * jet["gradient"].square().sum(dim=-1).reshape(-1))
            residuals.append(jet["laplacian"].reshape(-1))
        energy = torch.cat(energies)
        residual = torch.cat(residuals)
        if not bool(torch.isfinite(energy).all()) or not bool(torch.isfinite(residual).all()):
            raise RuntimeError("Non-finite value in reference-free Poisson physics validation.")
        abs_residual = residual.abs()
        near = self.near_hole
        bulk = ~near
        return PhysicsValidationScore(
            dirichlet_energy=float(energy.mean().item()),
            residual_mse=float(residual.square().mean().item()),
            residual_mean_abs=float(abs_residual.mean().item()),
            residual_p95_abs=float(torch.quantile(abs_residual, 0.95).item()),
            residual_max_abs=float(abs_residual.max().item()),
            near_hole_residual_mse=float(residual[near].square().mean().item()),
            bulk_residual_mse=float(residual[bulk].square().mean().item()),
            near_hole_count=int(near.sum().item()),
            bulk_count=int(bulk.sum().item()),
        )


class SoftPhysicsValidationScore:
    __slots__ = (
        "soft_task_sum",
        "pde_mse",
        "outer_boundary_mse",
        "inner_boundary_mse",
        "max_task_mse",
        "dirichlet_energy",
    )

    def __init__(
        self,
        *,
        pde_mse: float,
        outer_boundary_mse: float,
        inner_boundary_mse: float,
        dirichlet_energy: float,
    ):
        self.pde_mse = float(pde_mse)
        self.outer_boundary_mse = float(outer_boundary_mse)
        self.inner_boundary_mse = float(inner_boundary_mse)
        self.soft_task_sum = (
            self.pde_mse
            + self.outer_boundary_mse
            + self.inner_boundary_mse
        )
        self.max_task_mse = max(
            self.pde_mse,
            self.outer_boundary_mse,
            self.inner_boundary_mse,
        )
        self.dirichlet_energy = float(dirichlet_energy)

    def as_dict(self) -> dict[str, float]:
        return {
            "soft_task_sum": self.soft_task_sum,
            "pde_mse": self.pde_mse,
            "outer_boundary_mse": self.outer_boundary_mse,
            "inner_boundary_mse": self.inner_boundary_mse,
            "max_task_mse": self.max_task_mse,
            "dirichlet_energy": self.dirichlet_energy,
        }


class FixedSoftPhysicsMonitor:
    """Held-out PDE and Dirichlet task scores for an unconstrained solution."""

    def __init__(
        self,
        domain_points: torch.Tensor,
        outer_points: torch.Tensor,
        inner_points: torch.Tensor,
        *,
        batch_size: int,
    ):
        if USE_HARD_BC:
            raise ValueError("FixedSoftPhysicsMonitor requires hard boundary mode off.")
        self.domain_points = torch.as_tensor(
            domain_points, device=device, dtype=dtype
        ).detach().clone()
        self.outer_points = torch.as_tensor(
            outer_points, device=device, dtype=dtype
        ).detach().clone()
        self.inner_points = torch.as_tensor(
            inner_points, device=device, dtype=dtype
        ).detach().clone()
        if min(
            self.domain_points.size(0),
            self.outer_points.size(0),
            self.inner_points.size(0),
        ) <= 0:
            raise ValueError("Soft physics monitors require all three nonempty tasks.")
        self.batch_size = max(1, int(batch_size))

    @property
    def hashes(self) -> dict[str, str]:
        return {
            "domain": _point_set_hash(self.domain_points),
            "outer_boundary": _point_set_hash(self.outer_points),
            "inner_boundary": _point_set_hash(self.inner_points),
        }

    def evaluate(self) -> SoftPhysicsValidationScore:
        laplacian_parts = []
        energy_parts = []
        with torch.no_grad():
            for start in range(0, self.domain_points.size(0), self.batch_size):
                points = self.domain_points[start : start + self.batch_size]
                target = torch.zeros(
                    points.size(0), 1, device=points.device, dtype=points.dtype
                )
                cache = seg_adapt.build_cache(
                    (points, target),
                    segments=torch.arange(NUM_SEGMENTS, device=points.device),
                )
                laplacian = seg_adapt.base_model.grad_grad_trace_from_cache(cache)
                gradient = seg_adapt.grad(cache)
                laplacian_parts.append(laplacian.reshape(-1))
                energy_parts.append(
                    0.5 * gradient.square().sum(dim=-1).reshape(-1)
                )
            outer_prediction = seg_adapt.forward(self.outer_points).reshape(-1)
            inner_prediction = seg_adapt.forward(self.inner_points).reshape(-1)

        laplacian = torch.cat(laplacian_parts)
        energy = torch.cat(energy_parts)
        values = (laplacian, energy, outer_prediction, inner_prediction)
        if not all(bool(torch.isfinite(value).all()) for value in values):
            raise RuntimeError("Non-finite value in soft Poisson physics monitor.")
        return SoftPhysicsValidationScore(
            pde_mse=float(laplacian.square().mean().item()),
            outer_boundary_mse=float(
                (outer_prediction - float(OUTER_BC_VALUE)).square().mean().item()
            ),
            inner_boundary_mse=float(
                (inner_prediction - float(INNER_BC_VALUE)).square().mean().item()
            ),
            dirichlet_energy=float(energy.mean().item()),
        )


class SoftPhysicsCheckpointTracker:
    """Select the smallest held-out sum of the three SOTA-shaped objectives."""

    def __init__(self):
        self.criterion = "soft_task_sum"
        self.best_score = float("inf")
        self.best_vector = None
        self.best_iteration = None
        self.best_label = None
        self.history: list[dict[str, object]] = []

    def consider(
        self,
        optimizer,
        score: SoftPhysicsValidationScore,
        *,
        iteration: int,
        label: str,
    ) -> bool:
        metrics = score.as_dict()
        value = float(metrics[self.criterion])
        accepted = math.isfinite(value) and value < self.best_score
        self.history.append(
            {
                "iteration": int(iteration),
                "label": str(label),
                "selected": bool(accepted),
                **metrics,
            }
        )
        if accepted:
            self.best_score = value
            self.best_vector = optimizer.parameter_vector()
            self.best_iteration = int(iteration)
            self.best_label = str(label)
        return accepted

    def restore(self, optimizer) -> None:
        if self.best_vector is None:
            raise RuntimeError("No finite soft-physics checkpoint is available.")
        optimizer.load_parameter_vector(self.best_vector, reset_optimizer_state=True)


class PhysicsCheckpointTracker:
    """Keep the best optimizer vector using only fixed-cloud physics."""

    def __init__(
        self,
        criterion: str,
        *,
        max_residual_mse: float | None = None,
    ):
        if criterion not in {"dirichlet_energy", "residual_mse"}:
            raise ValueError(
                "Physics checkpoint metric must be 'dirichlet_energy' or 'residual_mse', "
                f"got {criterion!r}."
            )
        self.criterion = criterion
        if max_residual_mse is not None and (
            not math.isfinite(float(max_residual_mse))
            or float(max_residual_mse) <= 0.0
        ):
            raise ValueError("Physics checkpoint residual-MSE cap must be finite and positive.")
        self.max_residual_mse = (
            None if max_residual_mse is None else float(max_residual_mse)
        )
        self.best_score = float("inf")
        self.best_vector = None
        self.best_iteration = None
        self.best_block = None
        self.best_label = None
        self.history: list[dict[str, object]] = []

    def consider(
        self,
        optimizer,
        score: PhysicsValidationScore,
        *,
        iteration: int,
        block: int,
        label: str,
    ) -> bool:
        metrics = score.as_dict()
        value = float(metrics[self.criterion])
        eligible = (
            self.max_residual_mse is None
            or float(metrics["residual_mse"]) <= self.max_residual_mse
        )
        accepted = (
            eligible
            and bool(torch.isfinite(torch.tensor(value)))
            and value < self.best_score
        )
        record = {
            "iteration": int(iteration),
            "block": int(block),
            "label": str(label),
            "eligible": bool(eligible),
            "selected": accepted,
            **metrics,
        }
        self.history.append(record)
        if accepted:
            self.best_score = value
            self.best_vector = optimizer.parameter_vector()
            self.best_iteration = int(iteration)
            self.best_block = int(block)
            self.best_label = str(label)
        return accepted

    def restore(self, optimizer) -> None:
        if self.best_vector is None:
            raise RuntimeError("No finite physics checkpoint is available to restore.")
        optimizer.load_parameter_vector(self.best_vector, reset_optimizer_state=True)


def physical_residual_magnitude(points: torch.Tensor, *, batch_size: int) -> torch.Tensor:
    chunks = []
    batch_size = max(1, int(batch_size))
    for start in range(0, points.size(0), batch_size):
        jet = hard_solution_jet(points[start:start + batch_size])
        chunks.append(jet["laplacian"].reshape(-1).abs())
    scores = torch.cat(chunks)
    if not bool(torch.isfinite(scores).all()):
        raise RuntimeError("Non-finite candidate residual encountered during adaptive collocation.")
    return scores


def _group_rms(scores: torch.Tensor, group_size: int) -> torch.Tensor:
    group_size = max(1, int(group_size))
    if scores.numel() % group_size != 0:
        raise ValueError(f"Residual scores do not contain complete groups of {group_size}.")
    return scores.reshape(-1, group_size).square().mean(dim=1).sqrt()


def _stable_largest_indices(values: torch.Tensor, count: int) -> torch.Tensor:
    count = max(0, min(int(count), int(values.numel())))
    return torch.argsort(values, descending=True, stable=True)[:count]


def _point_set_hash(points: torch.Tensor) -> str:
    raw = points.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def _tensor_bundle_hash(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        tensor = torch.as_tensor(value).detach().to(device="cpu").contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()[:16]


def _capped_probability(signal: torch.Tensor, *, likelihood_ratio_cap: float) -> torch.Tensor:
    """Normalize positive scores with the constraint ``p_i <= cap / M``."""
    signal = torch.as_tensor(signal, dtype=torch.float64, device="cpu").reshape(-1)
    if signal.numel() == 0 or not bool(torch.isfinite(signal).all()) or bool((signal <= 0).any()):
        raise ValueError("Importance proposal scores must be finite, positive, and nonempty.")
    ratio_cap = float(likelihood_ratio_cap)
    if not math.isfinite(ratio_cap) or ratio_cap < 1.0:
        raise ValueError("Importance likelihood-ratio cap must be finite and at least 1.")
    count = int(signal.numel())
    cap = ratio_cap / float(count)
    if cap >= 1.0:
        return signal / signal.sum()

    probability = torch.zeros_like(signal)
    active = torch.ones(count, dtype=torch.bool)
    remaining_mass = 1.0
    for _ in range(count + 1):
        active_signal = signal[active]
        if active_signal.numel() == 0:
            break
        proposed = remaining_mass * active_signal / active_signal.sum()
        over = proposed > cap
        if not bool(over.any()):
            probability[active] = proposed
            remaining_mass = 0.0
            break
        active_indices = torch.nonzero(active, as_tuple=True)[0]
        capped_indices = active_indices[over]
        probability[capped_indices] = cap
        active[capped_indices] = False
        remaining_mass = 1.0 - float(probability.sum().item())
    if abs(float(probability.sum().item()) - 1.0) > 5e-13:
        raise RuntimeError("Failed to normalize the capped importance proposal.")
    if float(probability.max().item()) > cap * (1.0 + 5e-13):
        raise RuntimeError("Capped importance proposal exceeded its likelihood-ratio limit.")
    return probability


def _seeded_draws(
    probability: torch.Tensor,
    count: int,
    *,
    stream: int,
) -> torch.Tensor:
    probability = torch.as_tensor(probability, dtype=torch.float64, device="cpu").reshape(-1)
    count = int(count)
    if count <= 0:
        return torch.empty(0, dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(SEED) * 1_000_003 + int(stream))
    return torch.multinomial(
        probability,
        count,
        replacement=True,
        generator=generator,
    )


def _deterministic_mixture_draws(
    adaptive_probability: torch.Tensor,
    draw_count: int,
    *,
    adaptive_fraction: float,
    stream: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Draw fixed uniform/adaptive quotas with unbiased balance weights."""
    adaptive_probability = torch.as_tensor(
        adaptive_probability,
        dtype=torch.float64,
        device="cpu",
    ).reshape(-1)
    if adaptive_probability.numel() < 2:
        raise ValueError("Deterministic mixture requires at least two categories.")
    if not bool(torch.isfinite(adaptive_probability).all()) or bool(
        (adaptive_probability < 0).any()
    ):
        raise ValueError("Adaptive probabilities must be finite and nonnegative.")
    if abs(float(adaptive_probability.sum().item()) - 1.0) > 5e-13:
        raise ValueError("Adaptive probabilities must sum to one.")
    draw_count = int(draw_count)
    adaptive_fraction = float(adaptive_fraction)
    if draw_count <= 0:
        raise ValueError("Deterministic mixture draw count must be positive.")
    if not 0.0 <= adaptive_fraction < 1.0:
        raise ValueError("Deterministic mixture fraction must lie in [0, 1).")

    adaptive_draws = int(round(draw_count * adaptive_fraction))
    adaptive_draws = max(0, min(draw_count, adaptive_draws))
    uniform_draws = draw_count - adaptive_draws
    effective_fraction = float(adaptive_draws) / float(draw_count)
    uniform_probability = torch.full_like(
        adaptive_probability,
        1.0 / float(adaptive_probability.numel()),
    )
    mixture_probability = (
        (1.0 - effective_fraction) * uniform_probability
        + effective_fraction * adaptive_probability
    )
    uniform_indices = _seeded_draws(
        uniform_probability,
        uniform_draws,
        stream=stream + 1,
    )
    adaptive_indices = _seeded_draws(
        adaptive_probability,
        adaptive_draws,
        stream=stream + 2,
    )
    selected_indices = torch.cat((uniform_indices, adaptive_indices), dim=0)
    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(int(SEED) * 1_000_003 + int(stream) + 3)
    selected_indices = selected_indices[
        torch.randperm(draw_count, generator=shuffle_generator)
    ]
    weights = (
        uniform_probability[selected_indices]
        / mixture_probability[selected_indices]
    )
    return (
        selected_indices,
        weights,
        mixture_probability,
        uniform_draws,
        adaptive_draws,
    )


def importance_adaptive_resample(
    *,
    round_index: int,
    sample_count: int | None = None,
    pool_size: int | None = None,
    adaptive_fraction: float | None = None,
    score_power: float | None = None,
    score_quantile: float | None = None,
    likelihood_ratio_cap: float | None = None,
    d4_orbits: bool | None = None,
    candidate_sampler: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Draw a frozen, conditionally unbiased importance-weighted PDE cloud.

    The candidate pool is an empirical uniform measure.  Exact uniform and
    residual-proposal quotas are sampled with replacement and combined with
    deterministic-mixture balance weights ``u / q``.  No realized-weight
    normalization is applied.
    """
    round_index = int(round_index)
    sample_count = int(IMPORTANCE_SAMPLE_COUNT if sample_count is None else sample_count)
    pool_size = int(IMPORTANCE_POOL_SIZE if pool_size is None else pool_size)
    adaptive_fraction = float(
        IMPORTANCE_ADAPTIVE_FRACTION if adaptive_fraction is None else adaptive_fraction
    )
    score_power = float(IMPORTANCE_SCORE_POWER if score_power is None else score_power)
    score_quantile = float(
        IMPORTANCE_SCORE_QUANTILE if score_quantile is None else score_quantile
    )
    likelihood_ratio_cap = float(
        IMPORTANCE_LIKELIHOOD_RATIO_CAP
        if likelihood_ratio_cap is None
        else likelihood_ratio_cap
    )
    d4_orbits = bool(IMPORTANCE_D4_ORBITS if d4_orbits is None else d4_orbits)
    candidate_sampler = (
        IMPORTANCE_CANDIDATE_SAMPLER
        if candidate_sampler is None
        else str(candidate_sampler).strip().lower()
    )
    group_size = 8 if d4_orbits else 1
    if sample_count <= 0 or pool_size <= 0:
        raise ValueError("Importance sample and pool sizes must be positive.")
    if sample_count % group_size or pool_size % group_size:
        raise ValueError(
            f"Importance sizes must contain complete groups of {group_size}: "
            f"sample_count={sample_count}, pool_size={pool_size}."
        )
    if pool_size // group_size < 2:
        raise ValueError("Importance candidate pool must contain at least two groups.")
    if not 0.0 <= adaptive_fraction < 1.0:
        raise ValueError("Importance adaptive fraction must lie in [0, 1).")
    if not math.isfinite(score_power) or score_power <= 0.0:
        raise ValueError("Importance score power must be finite and positive.")
    if not 0.0 < score_quantile <= 1.0:
        raise ValueError("Importance score quantile must lie in (0, 1].")

    candidate_stream = 60_000 + 10 * round_index
    if d4_orbits:
        candidates = seeded_d4_domain_points(
            pool_size,
            stream=candidate_stream,
            sampler=candidate_sampler,
        )
    else:
        candidates = seeded_domain_points(
            pool_size,
            stream=candidate_stream,
            sampler=candidate_sampler,
        )
    residual_abs = physical_residual_magnitude(
        candidates,
        batch_size=RAR_SCORE_BATCH_SIZE,
    )
    group_count = pool_size // group_size
    candidate_groups = candidates.reshape(group_count, group_size, 2)
    residual_groups = residual_abs.reshape(group_count, group_size)
    group_rms = residual_groups.square().mean(dim=1).sqrt()

    clip_value = torch.quantile(group_rms, score_quantile)
    median = torch.quantile(group_rms, 0.5)
    p95 = torch.quantile(group_rms, 0.95)
    epsilon = max(
        1e-12,
        0.05 * float(median.item()),
        1e-3 * float(p95.item()),
    )
    signal = (group_rms.clamp_max(clip_value) + epsilon).pow(score_power)
    adaptive_probability = _capped_probability(
        signal,
        likelihood_ratio_cap=likelihood_ratio_cap,
    )

    draw_groups = sample_count // group_size
    uniform_probability = torch.full_like(
        adaptive_probability,
        1.0 / float(group_count),
    )
    (
        selected_indices,
        group_weights,
        mixture_probability,
        uniform_draws,
        adaptive_draws,
    ) = _deterministic_mixture_draws(
        adaptive_probability,
        draw_groups,
        adaptive_fraction=adaptive_fraction,
        stream=candidate_stream,
    )
    mixture_fraction = float(adaptive_draws) / float(draw_groups)
    selected_groups = candidate_groups.index_select(
        0,
        selected_indices.to(device=candidate_groups.device),
    )
    points = selected_groups.reshape(-1, 2)
    weights = group_weights.to(device=points.device, dtype=points.dtype).repeat_interleave(
        group_size
    )
    selected_residual = residual_groups.index_select(
        0,
        selected_indices.to(device=residual_groups.device),
    ).reshape(-1)

    multiplicity = torch.bincount(selected_indices, minlength=group_count).to(torch.float64)
    nonzero_multiplicity = multiplicity[multiplicity > 0]
    unique_groups = int(nonzero_multiplicity.numel())
    draw_weight = group_weights.to(torch.float64)
    draw_weight_ess = float(draw_weight.sum().square() / draw_weight.square().sum())
    category_weight = multiplicity * (
        uniform_probability / mixture_probability
    )
    category_weight = category_weight[category_weight > 0]
    multiplicity_ess = float(
        category_weight.sum().square() / category_weight.square().sum()
    )
    expected_unique = float(
        (
            1.0
            - (1.0 - uniform_probability).pow(uniform_draws)
            * (1.0 - adaptive_probability).pow(adaptive_draws)
        ).sum().item()
    )
    weighted_residual_mse = float(
        (weights * selected_residual.square()).mean().item()
    )
    candidate_residual_mse = float(residual_abs.square().mean().item())
    weight_mean = float(weights.mean().item())
    weight_std = float(weights.std(unbiased=False).item())
    diagnostics = {
        "round": round_index,
        "mode": "uniform_refresh" if adaptive_draws == 0 else "importance",
        "unbiased_for": "finite_uniform_candidate_pool",
        "self_normalized": False,
        "with_replacement": True,
        "candidate_sampler": candidate_sampler,
        "d4_orbits": d4_orbits,
        "group_size": group_size,
        "point_count": int(points.size(0)),
        "draw_groups": draw_groups,
        "pool_points": pool_size,
        "pool_groups": group_count,
        "uniform_draws": uniform_draws,
        "adaptive_draws": adaptive_draws,
        "adaptive_fraction_requested": adaptive_fraction,
        "adaptive_fraction_effective": mixture_fraction,
        "score_power": score_power,
        "score_quantile": score_quantile,
        "score_clip_value": float(clip_value.item()),
        "score_epsilon": epsilon,
        "score_clipped_fraction": float((group_rms > clip_value).to(torch.float64).mean()),
        "likelihood_ratio_cap": likelihood_ratio_cap,
        "proposal_ess": float(1.0 / mixture_probability.square().sum()),
        "proposal_ess_fraction": float(1.0 / mixture_probability.square().sum() / group_count),
        "proposal_entropy": float(
            -(mixture_probability * mixture_probability.log()).sum().item()
        ),
        "proposal_entropy_fraction": float(
            -(mixture_probability * mixture_probability.log()).sum().item()
            / math.log(group_count)
        ),
        "proposal_Mq_min": float(group_count * mixture_probability.min()),
        "proposal_Mq_max": float(group_count * mixture_probability.max()),
        "unique_groups": unique_groups,
        "unique_fraction": float(unique_groups / draw_groups),
        "duplicate_fraction": float(1.0 - unique_groups / draw_groups),
        "max_multiplicity": int(nonzero_multiplicity.max().item()),
        "expected_unique_groups": expected_unique,
        "draw_weight_mean": weight_mean,
        "draw_weight_std": weight_std,
        "draw_weight_cv": float(weight_std / max(abs(weight_mean), 1e-30)),
        "draw_weight_min": float(weights.min().item()),
        "draw_weight_p05": float(torch.quantile(weights, 0.05).item()),
        "draw_weight_p95": float(torch.quantile(weights, 0.95).item()),
        "draw_weight_max": float(weights.max().item()),
        "draw_weight_ess": draw_weight_ess * group_size,
        "draw_weight_ess_fraction": float(draw_weight_ess / draw_groups),
        "multiplicity_aware_ess": multiplicity_ess * group_size,
        "candidate_residual_mse": candidate_residual_mse,
        "selected_unweighted_residual_mse": float(selected_residual.square().mean().item()),
        "selected_weighted_residual_mse": weighted_residual_mse,
        "weighted_estimator_relative_error": float(
            (weighted_residual_mse - candidate_residual_mse)
            / max(candidate_residual_mse, 1e-30)
        ),
        "candidate_pool_hash": _point_set_hash(candidates),
        "proposal_hash": _tensor_bundle_hash(
            adaptive_probability,
            mixture_probability,
        ),
        "selected_index_hash": _tensor_bundle_hash(selected_indices),
        "point_weight_hash": _tensor_bundle_hash(points, weights),
    }
    return points, weights, diagnostics


def residual_adaptive_refine(
    current_points: torch.Tensor,
    *,
    anchor_points: torch.Tensor,
    round_index: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Build the next fixed cloud from anchors, residual peaks, and exploration."""
    current_points = torch.as_tensor(current_points, device=device, dtype=dtype)
    anchor_points = torch.as_tensor(anchor_points, device=device, dtype=dtype)
    group_size = 8 if RAR_D4_ORBITS else 1
    if current_points.size(0) % group_size or anchor_points.size(0) % group_size:
        raise ValueError(f"Adaptive Poisson clouds must contain complete groups of {group_size}.")
    total_groups = current_points.size(0) // group_size
    anchor_groups = anchor_points.size(0) // group_size
    if anchor_groups <= 0 or anchor_groups >= total_groups:
        raise ValueError("Adaptive anchors must occupy a strict subset of the training cloud.")

    adaptive_slots = total_groups - anchor_groups
    retain_groups = int(round(adaptive_slots * float(RAR_RETAIN_FRACTION)))
    retain_groups = max(0, min(adaptive_slots, retain_groups))
    replacement_groups = adaptive_slots - retain_groups
    exploit_groups = int(round(replacement_groups * float(RAR_EXPLOIT_FRACTION)))
    exploit_groups = max(0, min(replacement_groups, exploit_groups))
    explore_groups = replacement_groups - exploit_groups

    current_scores = physical_residual_magnitude(
        current_points, batch_size=RAR_SCORE_BATCH_SIZE
    )
    current_group_scores = _group_rms(current_scores, group_size)
    current_groups = current_points.reshape(total_groups, group_size, 2)
    adaptive_scores = current_group_scores[anchor_groups:]
    retain_idx = _stable_largest_indices(adaptive_scores, retain_groups)
    retained = current_groups[anchor_groups:][retain_idx].reshape(-1, 2)

    if RAR_D4_ORBITS:
        candidates = seeded_d4_domain_points(RAR_POOL_SIZE, stream=30_000 + int(round_index))
    else:
        candidates = seeded_domain_points(RAR_POOL_SIZE, stream=30_000 + int(round_index))
    candidate_scores = physical_residual_magnitude(
        candidates, batch_size=RAR_SCORE_BATCH_SIZE
    )
    candidate_group_scores = _group_rms(candidate_scores, group_size)
    candidate_groups = candidates.reshape(-1, group_size, 2)
    if RAR_MODE == "add":
        add_groups = max(1, int(RAR_ADD_POINTS) // group_size)
        add_groups = min(add_groups, int(candidate_groups.size(0)))
        add_idx = _stable_largest_indices(candidate_group_scores, add_groups)
        added = candidate_groups[add_idx].reshape(-1, 2)
        refined = torch.cat((current_points, added), dim=0)
        diagnostics = {
            "round": int(round_index),
            "mode": "add",
            "point_count": int(refined.size(0)),
            "previous_point_count": int(current_points.size(0)),
            "added_points": int(added.size(0)),
            "group_size": int(group_size),
            "current_residual_rms": float(current_scores.square().mean().sqrt().item()),
            "candidate_residual_rms": float(candidate_scores.square().mean().sqrt().item()),
            "candidate_residual_p95": float(torch.quantile(candidate_scores, 0.95).item()),
            "selected_candidate_group_min": float(candidate_group_scores[add_idx].min().item()),
            "point_set_hash": _point_set_hash(refined),
        }
        return refined, diagnostics
    if RAR_MODE != "replace":
        raise ValueError(f"Unknown Poisson RAR mode {RAR_MODE!r}; expected 'add' or 'replace'.")

    exploit_idx = _stable_largest_indices(candidate_group_scores, exploit_groups)
    exploited = candidate_groups[exploit_idx].reshape(-1, 2)
    explore_count = explore_groups * group_size
    if explore_count:
        if RAR_D4_ORBITS:
            explored = seeded_d4_domain_points(
                explore_count, stream=40_000 + int(round_index)
            )
        else:
            explored = seeded_domain_points(
                explore_count, stream=40_000 + int(round_index)
            )
    else:
        explored = current_points[:0]

    refined = torch.cat((anchor_points, retained, exploited, explored), dim=0)
    if refined.shape != current_points.shape:
        raise RuntimeError(
            f"Adaptive refinement changed point shape {tuple(current_points.shape)} -> {tuple(refined.shape)}."
        )
    diagnostics = {
        "round": int(round_index),
        "mode": "replace",
        "point_count": int(refined.size(0)),
        "group_size": int(group_size),
        "group_count": int(total_groups),
        "anchor_points": int(anchor_points.size(0)),
        "retained_points": int(retained.size(0)),
        "exploited_points": int(exploited.size(0)),
        "exploration_points": int(explored.size(0)),
        "current_residual_rms": float(current_scores.square().mean().sqrt().item()),
        "candidate_residual_rms": float(candidate_scores.square().mean().sqrt().item()),
        "candidate_residual_p95": float(torch.quantile(candidate_scores, 0.95).item()),
        "selected_candidate_group_min": (
            None if exploit_groups == 0 else float(candidate_group_scores[exploit_idx].min().item())
        ),
        "point_set_hash": _point_set_hash(refined),
    }
    return refined, diagnostics


def _adaptive_block_lengths(
    total_epochs: int,
    *,
    enabled: bool,
    warmup_epochs: int,
    rounds: int,
) -> list[int]:
    total_epochs = int(total_epochs)
    if total_epochs <= 0:
        return []
    rounds = max(0, int(rounds)) if enabled else 0
    rounds = min(rounds, max(0, total_epochs - 1))
    warmup = max(1, int(warmup_epochs))
    if rounds == 0 or total_epochs <= warmup:
        return [total_epochs]
    first = min(warmup, total_epochs - rounds)
    remaining = total_epochs - first
    quotient, remainder = divmod(remaining, rounds)
    return [first] + [quotient + int(index < remainder) for index in range(rounds)]


def lm_block_lengths(total_epochs: int, *, adaptive: bool) -> list[int]:
    return _adaptive_block_lengths(
        total_epochs,
        enabled=adaptive,
        warmup_epochs=RAR_WARMUP_EPOCHS,
        rounds=RAR_ROUNDS,
    )


def importance_block_lengths(total_epochs: int, *, adaptive: bool) -> list[int]:
    return _adaptive_block_lengths(
        total_epochs,
        enabled=adaptive,
        warmup_epochs=IMPORTANCE_WARMUP_EPOCHS,
        rounds=IMPORTANCE_ROUNDS,
    )


def physics_canonical_initialize(optimizer, provider) -> dict[str, float | int | bool]:
    """Solve the full amplitude-only PDE least-squares start reference-blind.

    ``provider`` may be one full-cloud provider or the regional providers from
    the cone split.  Concatenating the latter exactly reconstructs the original
    strong residual because their module weights are their row fractions.
    """
    providers = list(provider) if isinstance(provider, (list, tuple)) else [provider]
    caches = [item.build_cache(data=None) for item in providers]
    residual_parts = [cache["r"].reshape(-1) for cache in caches]
    row_parts = [
        item.residual_row_jacobian(cache).reshape(residual_part.numel(), -1)
        for item, cache, residual_part in zip(providers, caches, residual_parts)
    ]
    residual = torch.cat(residual_parts, dim=0)
    rows = torch.cat(row_parts, dim=0)
    representative = providers[0]
    parameter_count = int(rows.size(1))
    amplitude_count = int(seg_adapt.base_model.a_fit.numel())
    storage_mask = rows.new_zeros(parameter_count)
    storage_mask[:amplitude_count] = 1.0
    optimizer_mask = representative._tsop_to_provider_ostp(storage_mask).bool()
    amplitude_rows = rows[:, optimizer_mask]
    solution = torch.linalg.lstsq(
        amplitude_rows,
        -residual.unsqueeze(1),
        rcond=float(PHYSICS_CANONICAL_RCOND),
    ).solution[:, 0]
    delta_optimizer = rows.new_zeros(parameter_count)
    delta_optimizer[optimizer_mask] = solution
    delta_storage = representative._provider_ostp_to_tsop(delta_optimizer)
    initial_vector = optimizer.parameter_vector()
    initial_mse = float(residual.square().mean().item())
    optimizer.load_parameter_vector(initial_vector + delta_storage)
    candidate_residual = torch.cat(
        [item.build_cache(data=None)["r"].reshape(-1) for item in providers],
        dim=0,
    )
    candidate_mse = float(candidate_residual.square().mean().item())
    accepted = bool(torch.isfinite(candidate_residual).all()) and candidate_mse < initial_mse
    if not accepted:
        optimizer.load_parameter_vector(initial_vector)
    return {
        "enabled": True,
        "accepted": accepted,
        "rcond": float(PHYSICS_CANONICAL_RCOND),
        "amplitude_count": amplitude_count,
        "strong_provider_count": len(providers),
        "initial_residual_mse": initial_mse,
        "candidate_residual_mse": candidate_mse,
        "amplitude_update_norm": float(solution.norm().item()),
    }


def soft_objective_components(optimizer) -> dict[str, float]:
    """Evaluate the three independently normalized soft training objectives."""
    components: dict[str, float] = {}
    total = 0.0
    for residual_module in optimizer.residual_modules:
        label = str(getattr(residual_module, "cone_label", "objective"))
        provider = residual_module.providers[0]
        cache = provider.build_cache(data=None)
        residual = provider.residuals(cache, None).reshape(-1)
        raw_mse = float(residual.square().mean().item())
        weighted = float(residual_module.weight) * raw_mse
        components[f"{label}_mse"] = raw_mse
        components[f"{label}_weighted"] = weighted
        components[f"{label}_rows"] = float(residual.numel())
        total += weighted
    components["soft_task_sum"] = total
    return components


def soft_physics_canonical_initialize(
    optimizer,
    *,
    rcond: float | None = None,
) -> dict[str, object]:
    """Minimize the exact equal-mean soft task sum over amplitudes only."""
    if USE_HARD_BC:
        raise ValueError("Soft-physics canonical initialization requires hard BC off.")
    rcond = float(PHYSICS_CANONICAL_RCOND if rcond is None else rcond)
    if not math.isfinite(rcond) or rcond <= 0.0:
        raise ValueError("Soft canonical rcond must be finite and positive.")

    scaled_rows = []
    scaled_residuals = []
    providers = []
    initial_components = soft_objective_components(optimizer)
    for residual_module in optimizer.residual_modules:
        provider = residual_module.providers[0]
        cache = provider.build_cache(data=None)
        residual = provider.residuals(cache, None).reshape(-1)
        rows = provider.residual_row_jacobian(cache).reshape(residual.numel(), -1)
        denominator = residual_module._normalization_denominator(residual.numel())
        scale = math.sqrt(float(residual_module.weight) / float(denominator))
        scaled_rows.append(scale * rows)
        scaled_residuals.append(scale * residual)
        providers.append(provider)

    rows = torch.cat(scaled_rows, dim=0)
    residual = torch.cat(scaled_residuals, dim=0)
    representative = providers[0]
    parameter_count = int(rows.size(1))
    amplitude_count = int(seg_adapt.base_model.a_fit.numel())
    storage_mask = rows.new_zeros(parameter_count)
    storage_mask[:amplitude_count] = 1.0
    optimizer_mask = representative._tsop_to_provider_ostp(storage_mask).bool()
    amplitude_rows = rows[:, optimizer_mask]
    solution = torch.linalg.lstsq(
        amplitude_rows,
        -residual.unsqueeze(1),
        rcond=rcond,
    ).solution[:, 0]
    delta_optimizer = rows.new_zeros(parameter_count)
    delta_optimizer[optimizer_mask] = solution
    delta_storage = representative._provider_ostp_to_tsop(delta_optimizer)

    initial_vector = optimizer.parameter_vector()
    optimizer.load_parameter_vector(initial_vector + delta_storage)
    candidate_components = soft_objective_components(optimizer)
    accepted = bool(
        math.isfinite(float(candidate_components["soft_task_sum"]))
        and float(candidate_components["soft_task_sum"])
        < float(initial_components["soft_task_sum"])
    )
    if not accepted:
        optimizer.load_parameter_vector(initial_vector)
    selected_vector = optimizer.parameter_vector()
    nonamplitude_mask = ~storage_mask.bool()
    return {
        "enabled": True,
        "accepted": accepted,
        "reference_free": True,
        "rcond": rcond,
        "amplitude_count": amplitude_count,
        "parameter_count": parameter_count,
        "initial_components": initial_components,
        "candidate_components": candidate_components,
        "amplitude_update_norm": float(solution.norm().item()),
        "nonamplitude_update_norm": float(delta_storage[nonamplitude_mask].norm().item()),
        "initial_parameter_hash": _tensor_bundle_hash(initial_vector),
        "selected_parameter_hash": _tensor_bundle_hash(selected_vector),
    }


def run_soft_three_objective_lm(
    params,
    *,
    clouds: dict[str, object],
    monitor: FixedSoftPhysicsMonitor,
    total_epochs: int,
    checkpoint_every: int,
    cone_mode: str,
    canonical_init: bool,
    log_prefix: str,
) -> dict[str, object]:
    """Reference-blind LM screen on PDE/outer-BC/inner-BC mean objectives."""
    if USE_HARD_BC:
        raise ValueError("The soft three-objective screen requires hard BC off.")
    cone_mode = str(cone_mode).strip().lower()
    if cone_mode not in {"diagnose", "harmonic_on_violation"}:
        raise ValueError(
            "The paired soft screen uses 'diagnose' or 'harmonic_on_violation'."
        )
    total_epochs = int(total_epochs)
    checkpoint_every = int(checkpoint_every)
    if total_epochs <= 0 or checkpoint_every <= 0:
        raise ValueError("Soft screen epoch and checkpoint cadences must be positive.")

    cfg = LMConfig(
        verbose=False,
        iter_info=PRINT_EVERY,
        LM_strategy="direct_solve",
        max_iter=total_epochs,
        chisq_tol=0.0,
        cone_aware_mode=cone_mode,
        cone_feasibility_tol=float(CONE_FEASIBILITY_TOL),
        cone_diagnostic_every=1,
        force_simultaneous_solution=True,
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
    )
    optimizer = Predictive_LM_Optimizer(
        params,
        soft_three_objective_factories(clouds),
        cfg=cfg,
    )
    for residual_module in optimizer.residual_modules:
        residual_module.providers[0].prepare_epoch(0, device=device)

    tracker = SoftPhysicsCheckpointTracker()
    initial_vector = optimizer.parameter_vector()
    tracker.consider(
        optimizer,
        monitor.evaluate(),
        iteration=0,
        label="initial_soft_model",
    )
    canonical_report = None
    if canonical_init:
        canonical_report = soft_physics_canonical_initialize(optimizer)
        tracker.consider(
            optimizer,
            monitor.evaluate(),
            iteration=0,
            label="soft_physics_canonical_init",
        )
    post_canonical_vector = optimizer.parameter_vector()
    objective_start = soft_objective_components(optimizer)

    final_loss = None
    completed = 0
    started = time.perf_counter()
    for epoch in range(total_epochs):
        final_loss, _ = optimizer.step()
        completed += 1
        if completed % max(1, int(PRINT_EVERY)) == 0:
            print(
                f"[{log_prefix}] {completed:5d}  "
                f"chi2 = {float(final_loss):.3e}"
            )
        if (
            completed % checkpoint_every == 0
            or completed == total_epochs
            or optimizer.state["halt"]
        ):
            tracker.consider(
                optimizer,
                monitor.evaluate(),
                iteration=completed,
                label="soft_three_objective_lm",
            )
        if optimizer.state["halt"]:
            break
    wall_s = time.perf_counter() - started
    terminal_vector = optimizer.parameter_vector()
    terminal_physics = monitor.evaluate()
    objective_final = soft_objective_components(optimizer)
    return {
        "optimizer": optimizer,
        "tracker": tracker,
        "final_loss": None if final_loss is None else float(final_loss),
        "wall_s": wall_s,
        "requested_iterations": total_epochs,
        "completed_iterations": completed,
        "halted": bool(optimizer.state["halt"] and completed < total_epochs),
        "initial_parameter_hash": _tensor_bundle_hash(initial_vector),
        "post_canonical_parameter_hash": _tensor_bundle_hash(post_canonical_vector),
        "terminal_parameter_hash": _tensor_bundle_hash(terminal_vector),
        "canonical_init": canonical_report,
        "objective_components_start": objective_start,
        "objective_components_final": objective_final,
        "terminal_vector": terminal_vector,
        "terminal_physics": terminal_physics,
        "cone": {
            "mode": cone_mode,
            "feasibility_tol": float(CONE_FEASIBILITY_TOL),
            "history": list(optimizer.state.get("cone_history", [])),
            "interventions_total": int(
                optimizer.state.get("cone_interventions_total", 0)
            ),
            "conflicts_total": int(optimizer.state.get("cone_conflicts_total", 0)),
            "infeasibilities_total": int(
                optimizer.state.get("cone_infeasibilities_total", 0)
            ),
            "violations_total": int(
                optimizer.state.get("cone_violations_total", 0)
            ),
        },
    }


def evaluate_metrics(
    *,
    x_val: torch.Tensor,
    u_true: torch.Tensor,
    bc_xy: torch.Tensor,
    x_res: torch.Tensor,
) -> dict[str, float | dict[str, float]]:
    lift_metrics = {}
    with torch.no_grad():
        raw_val = seg_adapt.forward(x_val)
        u_pred = transformed_solution(x_val, raw_val)
        val_l2re = relative_l2_error(u_pred, u_true)
        val_rmse = rmse(u_pred, u_true)
        if USE_HARD_BC:
            lift_values = hard_bc_lifting_values(x_val)
            lift_metrics = {
                "lift_only_validation_l2re": relative_l2_error(lift_values["g"], u_true),
                "lift_phi_max": float(lift_values["phi"].abs().max().item()),
                "raw_validation_rms": float(torch.sqrt(torch.mean(raw_val.square())).item()),
            }

        if USE_HARD_BC:
            res_stats = residual_summary(hard_solution_jet(x_res)["laplacian"])
        else:
            y_zero = torch.zeros(x_res.size(0), 1, device=device, dtype=dtype)
            mc_val = seg_adapt.build_cache((x_res, y_zero))
            try:
                lap_val = seg_adapt.base_model.grad_grad_trace_from_cache(mc_val)
            except Exception:
                lap_val = seg_adapt.base_model.grad_grad(x_res).diagonal(0, -2, -1).sum(-1)
            res_stats = residual_summary(lap_val)

        bc_true = boundary_target(bc_xy)
        bc_pred = transformed_solution(bc_xy, seg_adapt.forward(bc_xy))
        outer_mask = outer_boundary_mask(bc_xy)
        inner_mask = ~outer_mask
        bc_rmse = rmse(bc_pred, bc_true)
        outer_bc_rmse = rmse(bc_pred[outer_mask], bc_true[outer_mask]) if bool(outer_mask.any()) else 0.0
        inner_bc_rmse = rmse(bc_pred[inner_mask], bc_true[inner_mask]) if bool(inner_mask.any()) else 0.0

    return {
        "validation_l2re": val_l2re,
        "validation_rmse": val_rmse,
        "validation_ref_point_count": int(x_val.size(0)),
        "boundary_rmse": bc_rmse,
        "outer_boundary_rmse": outer_bc_rmse,
        "inner_boundary_rmse": inner_bc_rmse,
        "residual": res_stats,
        **lift_metrics,
    }


def run_lm_blocks(
    params,
    *,
    total_epochs: int,
    adaptive: bool,
    checkpoint: bool,
    log_prefix: str,
    importance_adaptive: bool = False,
    uniform_refresh: bool = False,
    dirichlet_regularization: bool = False,
    checkpoint_max_residual_mse: float | None = None,
) -> dict[str, object]:
    """Train on immutable collocation blocks and select without reference data."""
    if adaptive and not USE_HARD_BC:
        raise ValueError("Residual-adaptive Poisson training requires hard boundary mode.")
    if importance_adaptive and not USE_HARD_BC:
        raise ValueError("Importance-adaptive Poisson training requires hard boundary mode.")
    if uniform_refresh and not USE_HARD_BC:
        raise ValueError("Uniform Poisson collocation refresh requires hard boundary mode.")
    if sum(bool(flag) for flag in (adaptive, importance_adaptive, uniform_refresh)) > 1:
        raise ValueError(
            "Top-residual RAR, importance-adaptive collocation, and uniform refresh "
            "are mutually exclusive."
        )
    if checkpoint and not USE_HARD_BC:
        raise ValueError("Reference-free Poisson physics checkpointing requires hard boundary mode.")
    if PHYSICS_CANONICAL_INIT and not USE_HARD_BC:
        raise ValueError("PDE-canonical Poisson initialization requires hard boundary mode.")
    if dirichlet_regularization and not USE_HARD_BC:
        raise ValueError("Dirichlet regularization requires hard boundary mode.")
    if dirichlet_regularization and (
        not math.isfinite(float(DIRICHLET_REGULARIZATION_WEIGHT))
        or float(DIRICHLET_REGULARIZATION_WEIGHT) <= 0.0
    ):
        raise ValueError("Enabled Dirichlet regularization requires a finite positive weight.")
    cone_active = CONE_AWARE_MODE != "none"
    if cone_active and not USE_HARD_BC:
        raise ValueError("The Poisson cone pilot requires the exact hard-boundary formulation.")
    if cone_active and not dirichlet_regularization:
        raise ValueError(
            "The three-objective cone pilot requires the exact Dirichlet-energy objective."
        )
    if cone_active and (
        not math.isfinite(float(CONE_NEAR_HOLE_WIDTH))
        or float(CONE_NEAR_HOLE_WIDTH) <= 0.0
    ):
        raise ValueError("The cone near-hole width must be finite and positive.")
    weighted_resampling = bool(importance_adaptive or uniform_refresh)
    blocks = (
        importance_block_lengths(total_epochs, adaptive=True)
        if weighted_resampling
        else lm_block_lengths(total_epochs, adaptive=adaptive)
    )
    initial_points = None
    if PINNED_POINTS:
        if PINNED_D4_POINTS:
            initial_points = seeded_d4_domain_points(N_COLLOCATION, stream=10_000)
        else:
            initial_points = seeded_domain_points(N_COLLOCATION, stream=10_000)
    current_points = initial_points
    current_weights = None
    anchor_points = None
    if adaptive and initial_points is not None:
        group_size = 8 if RAR_D4_ORBITS else 1
        total_groups = int(N_COLLOCATION) // group_size
        anchor_groups = int(round(total_groups * float(RAR_ANCHOR_FRACTION)))
        anchor_groups = max(1, min(total_groups - 1, anchor_groups))
        anchor_points = initial_points[:anchor_groups * group_size].clone()

    monitor = None
    tracker = None
    if checkpoint:
        physics_points = seeded_d4_domain_points(PHYSICS_CHECKPOINT_POINTS, stream=20_000)
        monitor = FixedPhysicsMonitor(physics_points, batch_size=RAR_SCORE_BATCH_SIZE)
        tracker = PhysicsCheckpointTracker(
            PHYSICS_CHECKPOINT_METRIC,
            max_residual_mse=checkpoint_max_residual_mse,
        )

    energy_points = None
    energy_metadata: dict[str, object] = {
        "enabled": bool(dirichlet_regularization),
        "weight": float(DIRICHLET_REGULARIZATION_WEIGHT),
        "point_count": 0,
        "point_set_hash": None,
        "d4_closed": bool(DIRICHLET_REGULARIZATION_D4),
        "sampler": DIRICHLET_REGULARIZATION_SAMPLER,
        "stream": 70_000,
        "objective_convention": (
            "phi = 0.5 * strong_mse + weight * dirichlet_energy"
        ),
    }
    if dirichlet_regularization:
        point_count = int(DIRICHLET_REGULARIZATION_POINTS)
        if DIRICHLET_REGULARIZATION_D4:
            energy_points = seeded_d4_domain_points(
                point_count,
                stream=70_000,
                sampler=DIRICHLET_REGULARIZATION_SAMPLER,
            )
        else:
            energy_points = seeded_domain_points(
                point_count,
                stream=70_000,
                sampler=DIRICHLET_REGULARIZATION_SAMPLER,
            )
        energy_metadata["point_count"] = int(energy_points.size(0))
        energy_metadata["point_set_hash"] = _point_set_hash(energy_points)

    block_history: list[dict[str, object]] = []
    refinement_history: list[dict[str, object]] = []
    canonical_report = None
    last_optimizer = None
    final_loss = None
    global_iteration = 0
    t0 = time.perf_counter()

    for block_index, block_epochs in enumerate(blocks):
        if block_index > 0 and weighted_resampling:
            if tracker is not None and IMPORTANCE_RESTORE_BEST:
                tracker.restore(last_optimizer)
            current_points, current_weights, refinement = importance_adaptive_resample(
                round_index=block_index - 1,
                adaptive_fraction=(
                    IMPORTANCE_ADAPTIVE_FRACTION if importance_adaptive else 0.0
                ),
            )
            refinement_history.append(refinement)
        elif block_index > 0 and adaptive:
            if anchor_points is None:
                group_size = 8 if RAR_D4_ORBITS else 1
                total_groups = int(current_points.size(0)) // group_size
                anchor_groups = int(round(total_groups * float(RAR_ANCHOR_FRACTION)))
                anchor_groups = max(1, min(total_groups - 1, anchor_groups))
                anchor_points = current_points[:anchor_groups * group_size].clone()
            current_points, refinement = residual_adaptive_refine(
                current_points,
                anchor_points=anchor_points,
                round_index=block_index - 1,
            )
            current_weights = None
            refinement_history.append(refinement)

        fixed_points = None if current_points is None else current_points.detach().clone()
        fixed_weights = None if current_weights is None else current_weights.detach().clone()
        # A cone split must share one and only one strong cloud.  Drawing it
        # here consumes the same sampler call that the unsplit provider would
        # otherwise make in prepare_epoch, then both regional providers receive
        # immutable subsets of that cloud.
        if cone_active and fixed_points is None:
            fixed_points = poisson_sampler(
                N_COLLOCATION,
                None,
                device,
                dtype,
            ).detach().clone()

        split_metadata = None
        if cone_active:
            split_metadata = split_strong_objective_cloud(fixed_points, fixed_weights)

            def near_factory(
                _optim,
                points=split_metadata["near_points"],
                weights=split_metadata["near_weights"],
                module_weight=float(split_metadata["near_fraction"]),
            ):
                return poisson_factory(
                    _optim,
                    collocation_points=points,
                    collocation_weights=weights,
                    module_weight=module_weight,
                    cone_objective=True,
                    cone_label="near_hole_strong",
                )

            def bulk_factory(
                _optim,
                points=split_metadata["bulk_points"],
                weights=split_metadata["bulk_weights"],
                module_weight=float(split_metadata["bulk_fraction"]),
            ):
                return poisson_factory(
                    _optim,
                    collocation_points=points,
                    collocation_weights=weights,
                    module_weight=module_weight,
                    cone_objective=True,
                    cone_label="bulk_strong",
                )

            factories = [near_factory, bulk_factory]
            strong_module_count = 2
        else:

            def block_factory(_optim, points=fixed_points, weights=fixed_weights):
                return poisson_factory(
                    _optim,
                    collocation_points=points,
                    collocation_weights=weights,
                )

            factories = [block_factory]
            strong_module_count = 1

        if dirichlet_regularization:

            def energy_factory(
                _optim,
                points=energy_points,
                module_weight=float(DIRICHLET_REGULARIZATION_WEIGHT),
            ):
                return dirichlet_energy_factory(
                    _optim,
                    collocation_points=points,
                    module_weight=module_weight,
                    cone_objective=cone_active,
                    cone_label="dirichlet_energy",
                )

            factories.append(energy_factory)

        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy="direct_solve",
            max_iter=int(block_epochs),
            # A rejected first cone-safe proposal has zero scalar improvement;
            # do not misclassify that as convergence before damping can adapt.
            chisq_tol=0.0 if cone_active else 1e-12,
            cone_aware_mode=CONE_AWARE_MODE,
            cone_feasibility_tol=float(CONE_FEASIBILITY_TOL),
            cone_diagnostic_every=int(CONE_DIAGNOSTIC_EVERY),
            force_simultaneous_solution=bool(cone_active),
            use_quadratic_extrapolation=not cone_active,
            linear_refinement=not cone_active,
            auto_enable_linear_refinement=not cone_active,
            lbfgs_escape_enable=not cone_active,
        )
        if block_index:
            # Segment selection may replace the model's fitted Parameter
            # objects. Each optimizer block must therefore bind the current
            # live objects rather than identities captured before block zero.
            params = list(model.parameters())
        optimizer = Predictive_LM_Optimizer(params, factories, cfg=cfg)
        strong_modules = optimizer.residual_modules[:strong_module_count]
        strong_providers = [rm.providers[0] for rm in strong_modules]
        for strong_provider in strong_providers:
            strong_provider.prepare_epoch(0, device=device)
        provider = strong_providers[0]
        energy_module = None
        if dirichlet_regularization:
            energy_module = optimizer.residual_modules[strong_module_count]
            for energy_provider in energy_module.providers:
                energy_provider.prepare_epoch(0, device=device)
        last_optimizer = optimizer

        if block_index == 0 and tracker is not None:
            tracker.consider(
                optimizer,
                monitor.evaluate(),
                iteration=global_iteration,
                block=block_index,
                label="initial_hard_lift",
            )
        if block_index == 0 and PHYSICS_CANONICAL_INIT:
            # Preserve the selected protocol's canonical start exactly: solve on
            # the original full cloud in its original row order, even though the
            # training optimizer below sees the same rows partitioned by region.
            canonical_provider = provider
            if cone_active:
                canonical_provider = poisson_factory(
                    None,
                    collocation_points=fixed_points,
                    collocation_weights=fixed_weights,
                ).providers[0]
                canonical_provider.prepare_epoch(0, device=device)
            canonical_report = physics_canonical_initialize(
                optimizer,
                canonical_provider,
            )
            if tracker is not None:
                tracker.consider(
                    optimizer,
                    monitor.evaluate(),
                    iteration=global_iteration,
                    block=block_index,
                    label="physics_canonical_init",
                )

        def objective_components() -> dict[str, float]:
            # Diagnostics deliberately bypass ``optimizer.accum_f_sq`` because
            # that acceptance-oriented path updates optimizer bookkeeping.  A
            # monitor must not alter the subsequent LM trajectory.
            strong_f_sq = 0.0
            regional: dict[str, float] = {}
            for strong_module, strong_provider in zip(strong_modules, strong_providers):
                strong_cache = strong_provider.build_cache(data=None)
                strong_residual = strong_provider.residuals(strong_cache, None)
                strong_weights = strong_cache.get("importance_weights", None)
                if strong_weights is None:
                    raw_mse = float(strong_residual.square().mean().item())
                else:
                    strong_weights = torch.as_tensor(
                        strong_weights,
                        device=strong_residual.device,
                        dtype=strong_residual.dtype,
                    ).reshape_as(strong_residual)
                    raw_mse = float(
                        (strong_weights * strong_residual.square()).mean().item()
                    )
                strong_f_sq += float(strong_module.weight) * raw_mse
                label = str(getattr(strong_module, "cone_label", "strong"))
                regional[f"{label}_raw_mse"] = raw_mse
                regional[f"{label}_rows"] = float(strong_residual.numel())
            raw_axis_mse = []
            for energy_provider in energy_module.providers:
                energy_cache = energy_provider.build_cache(data=None)
                energy_residual = energy_provider.residuals(energy_cache, None)
                raw_axis_mse.append(float(energy_residual.square().mean().item()))
            physical_energy = 0.5 * sum(raw_axis_mse)
            energy_f_sq = (
                float(DIRICHLET_REGULARIZATION_WEIGHT) * sum(raw_axis_mse)
            )
            ratio = energy_f_sq / max(strong_f_sq, 1e-30)
            return {
                "strong_f_sq": strong_f_sq,
                "weighted_energy_f_sq": energy_f_sq,
                "training_dirichlet_energy": physical_energy,
                "energy_to_strong_phi_ratio": ratio,
                "total_f_sq": strong_f_sq + energy_f_sq,
                **regional,
            }

        start_components = objective_components() if dirichlet_regularization else None

        block_start = global_iteration
        block_last_loss = None
        for local_epoch in range(int(block_epochs)):
            block_last_loss, _ = optimizer.step()
            final_loss = block_last_loss
            global_iteration += 1
            if global_iteration % max(1, int(PRINT_EVERY)) == 0:
                print(
                    f"[{log_prefix}] {global_iteration:5d}  "
                    f"block={block_index} chi2 = {block_last_loss:.3e}"
                )
            should_check = (
                tracker is not None
                and (
                    global_iteration % max(1, int(PHYSICS_CHECKPOINT_EVERY)) == 0
                    or local_epoch + 1 == int(block_epochs)
                    or optimizer.state["halt"]
                )
            )
            if should_check:
                if importance_adaptive and fixed_weights is not None:
                    checkpoint_label = "importance_lm"
                elif uniform_refresh and fixed_weights is not None:
                    checkpoint_label = "uniform_refresh_lm"
                else:
                    checkpoint_label = "lm"
                if dirichlet_regularization:
                    checkpoint_label = (
                        "strong_energy_lm"
                        if checkpoint_label == "lm"
                        else checkpoint_label.replace("_lm", "_energy_lm")
                    )
                tracker.consider(
                    optimizer,
                    monitor.evaluate(),
                    iteration=global_iteration,
                    block=block_index,
                    label=checkpoint_label,
                )
            if optimizer.state["halt"]:
                break

        current_points = (
            fixed_points.detach().clone()
            if cone_active
            else provider._x.detach().clone()
        )
        has_explicit_weights = fixed_weights is not None
        has_nontrivial_weights = bool(
            has_explicit_weights
            and not torch.equal(fixed_weights, torch.ones_like(fixed_weights))
        )
        final_components = objective_components() if dirichlet_regularization else None
        block_history.append(
            {
                "block": int(block_index),
                "requested_epochs": int(block_epochs),
                "completed_epochs": int(global_iteration - block_start),
                "global_iteration_end": int(global_iteration),
                "final_loss": None if block_last_loss is None else float(block_last_loss),
                "collocation_count": int(current_points.size(0)),
                "point_set_hash": _point_set_hash(current_points),
                "explicit_collocation_weights": has_explicit_weights,
                "importance_weighted": has_nontrivial_weights,
                "point_weight_hash": (
                    None
                    if fixed_weights is None
                    else _tensor_bundle_hash(current_points, fixed_weights)
                ),
                "importance_weight_mean": (
                    None if fixed_weights is None else float(fixed_weights.mean().item())
                ),
                "importance_weight_min": (
                    None if fixed_weights is None else float(fixed_weights.min().item())
                ),
                "importance_weight_max": (
                    None if fixed_weights is None else float(fixed_weights.max().item())
                ),
                "objective_components_start": start_components,
                "objective_components_final": final_components,
                "cone_objectives": (
                    None
                    if split_metadata is None
                    else {
                        "mode": CONE_AWARE_MODE,
                        "near_hole_width": float(CONE_NEAR_HOLE_WIDTH),
                        "near_rows": int(split_metadata["near_points"].size(0)),
                        "bulk_rows": int(split_metadata["bulk_points"].size(0)),
                        "near_weight": float(split_metadata["near_fraction"]),
                        "bulk_weight": float(split_metadata["bulk_fraction"]),
                        "energy_weight": float(DIRICHLET_REGULARIZATION_WEIGHT),
                    }
                ),
                "cone_history": list(optimizer.state.get("cone_history", [])),
                "cone_interventions_total": int(
                    optimizer.state.get("cone_interventions_total", 0)
                ),
                "cone_conflicts_total": int(
                    optimizer.state.get("cone_conflicts_total", 0)
                ),
            }
        )

    elapsed = time.perf_counter() - t0
    if last_optimizer is None:
        raise RuntimeError("LM block schedule produced no optimizer.")
    terminal_vector = last_optimizer.parameter_vector()
    terminal_physics = None if monitor is None else monitor.evaluate()
    return {
        "final_loss": final_loss,
        "wall_s": elapsed,
        "optimizer": last_optimizer,
        "monitor": monitor,
        "tracker": tracker,
        "terminal_vector": terminal_vector,
        "terminal_physics": terminal_physics,
        "global_iterations": int(global_iteration),
        "blocks": block_history,
        "refinements": refinement_history,
        "canonical_init": canonical_report,
        "dirichlet_regularization": energy_metadata,
        "cone_aware": {
            "mode": CONE_AWARE_MODE,
            "near_hole_width": float(CONE_NEAR_HOLE_WIDTH),
            "feasibility_tol": float(CONE_FEASIBILITY_TOL),
            "diagnostic_every": int(CONE_DIAGNOSTIC_EVERY),
            "interventions_total": sum(
                int(block.get("cone_interventions_total", 0)) for block in block_history
            ),
            "conflicts_total": sum(
                int(block.get("cone_conflicts_total", 0)) for block in block_history
            ),
        },
        "final_collocation_points": current_points,
        "final_collocation_weights": current_weights,
    }


def validation_residual_cloud() -> torch.Tensor:
    """Build the reporting cloud whose RNG consumption precedes LM training."""
    if USE_HARD_BC and PINNED_POINTS and int(N_VAL) % 8 == 0:
        return seeded_d4_domain_points(N_VAL, stream=50_000)
    return sample_box_minus_circles(
        N_VAL,
        bounds=BOUNDS,
        circles=CIRCLES,
        device=device,
        dtype=dtype,
    )


def main() -> int:
    params = list(model.parameters())
    t0 = time.perf_counter()
    residual_module = (
        poisson_factory(None)
        if OPT_SCHEDULE in {"adam", "adam_lm", "adam_compare"}
        else None
    )
    x_val = u_true = None
    if residual_module is not None:
        x_val, u_true = load_reference_cloud(device=device, dtype=dtype)
    bc_xy = BC_POINTS.to(device=device, dtype=dtype)
    x_res = validation_residual_cloud()

    adam_final_loss = None
    adam_stage_metrics = None
    adam_continue_loss = None
    adam_continue_metrics = None
    adam_prefix_optimizer_state = None
    protocol = None
    lm_run = None
    if OPT_SCHEDULE in {"adam", "adam_lm", "adam_compare"}:
        adam_run = run_adam_phase(
            residual_module,
            params,
            device=device,
            dtype=dtype,
            epochs=ADAM_EPOCHS,
            lr=ADAM_LR,
            weight_decay=ADAM_WEIGHT_DECAY,
            print_every=ADAM_PRINT_EVERY,
            log_prefix=f"{CASE_NAME} Adam",
            return_optimizer_state=(OPT_SCHEDULE == "adam_compare"),
        )
        if OPT_SCHEDULE == "adam_compare":
            adam_final_loss, adam_wall_s, adam_prefix_optimizer_state = adam_run
        else:
            adam_final_loss, adam_wall_s = adam_run
        adam_stage_metrics = evaluate_metrics(x_val=x_val, u_true=u_true, bc_xy=bc_xy, x_res=x_res)
    else:
        adam_wall_s = 0.0

    final_loss = None
    lm_wall_s = 0.0
    if OPT_SCHEDULE in {"lm", "adam_lm"} and LM_EPOCHS > 0:
        lm_run = run_lm_blocks(
            params,
            total_epochs=LM_EPOCHS,
            adaptive=bool(RAR_ENABLED),
            importance_adaptive=bool(IMPORTANCE_ADAPTIVE_ENABLED),
            uniform_refresh=bool(UNIFORM_REFRESH_ENABLED),
            dirichlet_regularization=bool(DIRICHLET_REGULARIZATION_ENABLED),
            checkpoint_max_residual_mse=PHYSICS_CHECKPOINT_MAX_RESIDUAL_MSE,
            checkpoint=bool(PHYSICS_CHECKPOINT),
            log_prefix=CASE_NAME,
        )
        final_loss = lm_run["final_loss"]
        lm_wall_s = float(lm_run["wall_s"])
        optim = lm_run["optimizer"]
    elif OPT_SCHEDULE == "adam_compare":
        fork_state = clone_module_state(model)
        fork_rng_state = clone_rng_state()
        adam_continue_loss, adam_continue_wall_s = run_adam_phase(
            residual_module,
            params,
            device=device,
            dtype=dtype,
            epochs=ADAM_COMPARE_EPOCHS,
            lr=ADAM_LR,
            weight_decay=ADAM_WEIGHT_DECAY,
            print_every=ADAM_PRINT_EVERY,
            log_prefix=f"{CASE_NAME} Adam-Continue",
            optimizer_state=adam_prefix_optimizer_state,
            epoch_offset=ADAM_EPOCHS,
        )
        adam_continue_metrics = evaluate_metrics(x_val=x_val, u_true=u_true, bc_xy=bc_xy, x_res=x_res)

        model.load_state_dict(fork_state)
        restore_rng_state(fork_rng_state)
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy="direct_solve",
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    selection = None
    terminal_metrics = None
    selected_vector = None
    if lm_run is not None and lm_run["tracker"] is not None:
        tracker = lm_run["tracker"]
        monitor = lm_run["monitor"]
        # Freeze and restore the reference-free choice before official FEM data
        # are even loaded.  Terminal metrics are evaluated later by a temporary
        # parameter swap that cannot alter the already-recorded selection.
        tracker.restore(lm_run["optimizer"])
        selected_vector = lm_run["optimizer"].parameter_vector()
        selected_physics = monitor.evaluate()
        tolerance = 5e-12 * max(1.0, abs(float(tracker.best_score)))
        if abs(float(selected_physics.as_dict()[tracker.criterion]) - float(tracker.best_score)) > tolerance:
            raise RuntimeError("Restored Poisson physics checkpoint does not reproduce its selection score.")
        selection = {
            "criterion": tracker.criterion,
            "max_residual_mse": tracker.max_residual_mse,
            "reference_free": True,
            "point_count": int(monitor.points.size(0)),
            "check_every": int(PHYSICS_CHECKPOINT_EVERY),
            "selected_iteration": tracker.best_iteration,
            "selected_block": tracker.best_block,
            "selected_label": tracker.best_label,
            "selected_score": float(tracker.best_score),
            "selected_physics": selected_physics.as_dict(),
            "terminal_iteration": int(lm_run["global_iterations"]),
            "terminal_physics": lm_run["terminal_physics"].as_dict(),
            "selected_is_terminal": bool(
                torch.equal(tracker.best_vector, lm_run["terminal_vector"])
            ),
            "history": tracker.history,
        }
    if x_val is None or u_true is None:
        x_val, u_true = load_reference_cloud(device=device, dtype=dtype)
    final_metrics = evaluate_metrics(x_val=x_val, u_true=u_true, bc_xy=bc_xy, x_res=x_res)
    if selection is not None:
        if selection["selected_is_terminal"]:
            terminal_metrics = dict(final_metrics)
        else:
            lm_run["optimizer"].load_parameter_vector(lm_run["terminal_vector"])
            terminal_metrics = evaluate_metrics(
                x_val=x_val,
                u_true=u_true,
                bc_xy=bc_xy,
                x_res=x_res,
            )
            lm_run["optimizer"].load_parameter_vector(selected_vector)
    wall_s = time.perf_counter() - t0
    if OPT_SCHEDULE == "adam_compare":
        protocol = {
            "kind": "adam_continue_vs_adam_lm",
            "primary_metric_name": "validation_l2re",
            "adam_prefix": {
                "epochs": ADAM_EPOCHS,
                "wall_s": adam_wall_s,
                "final_loss": adam_final_loss,
                "metrics": adam_stage_metrics,
            },
            "adam_continue": {
                "epochs": ADAM_COMPARE_EPOCHS,
                "wall_s": adam_continue_wall_s,
                "final_loss": adam_continue_loss,
                "metrics": adam_continue_metrics,
            },
            "adam_lm": {
                "lm_epochs": LM_EPOCHS,
                "wall_s": lm_wall_s,
                "lm_final_loss": None if final_loss is None else float(final_loss),
                "metrics": final_metrics,
            },
        }

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "exact_official_poisson2d_classic",
        "device": str(device),
        "seed": SEED,
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "effective_n_bc": 0 if USE_HARD_BC else N_BC,
            "n_outer_edge": N_OUTER_EDGE,
            "n_per_circle": N_PER_CIRCLE,
            "training_outer_bc_rows": int(outer_boundary_mask(TRAIN_BC_POINTS).sum().item()),
            "training_inner_bc_rows": int((~outer_boundary_mask(TRAIN_BC_POINTS)).sum().item()),
            "static_points": STATIC_POINTS,
            "pinned_points": PINNED_POINTS,
            "pinned_d4_points": PINNED_D4_POINTS,
            "pinned_sampler": PINNED_SAMPLER,
            "hard_bc": USE_HARD_BC,
            "hard_bc_barrier_scale": HARD_BC_BARRIER_SCALE,
            "hard_bc_blend_scale": HARD_BC_BLEND_SCALE,
            "hard_bc_zero_correction_init": HARD_BC_ZERO_CORRECTION_INIT,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "optimizer_schedule": OPT_SCHEDULE,
            "adam_epochs": ADAM_EPOCHS,
            "adam_compare_epochs": ADAM_COMPARE_EPOCHS,
            "adam_lr": ADAM_LR,
            "adam_weight_decay": ADAM_WEIGHT_DECAY,
            "lm_epochs": LM_EPOCHS,
            "rar_enabled": RAR_ENABLED,
            "rar_warmup_epochs": RAR_WARMUP_EPOCHS,
            "rar_rounds": RAR_ROUNDS,
            "rar_pool_size": RAR_POOL_SIZE,
            "rar_mode": RAR_MODE,
            "rar_add_points": RAR_ADD_POINTS,
            "rar_anchor_fraction": RAR_ANCHOR_FRACTION,
            "rar_retain_fraction": RAR_RETAIN_FRACTION,
            "rar_exploit_fraction": RAR_EXPLOIT_FRACTION,
            "rar_score_batch_size": RAR_SCORE_BATCH_SIZE,
            "rar_d4_orbits": RAR_D4_ORBITS,
            "importance_adaptive_enabled": IMPORTANCE_ADAPTIVE_ENABLED,
            "importance_warmup_epochs": IMPORTANCE_WARMUP_EPOCHS,
            "importance_rounds": IMPORTANCE_ROUNDS,
            "importance_pool_size": IMPORTANCE_POOL_SIZE,
            "importance_sample_count": IMPORTANCE_SAMPLE_COUNT,
            "importance_adaptive_fraction": IMPORTANCE_ADAPTIVE_FRACTION,
            "importance_score_power": IMPORTANCE_SCORE_POWER,
            "importance_score_quantile": IMPORTANCE_SCORE_QUANTILE,
            "importance_likelihood_ratio_cap": IMPORTANCE_LIKELIHOOD_RATIO_CAP,
            "importance_d4_orbits": IMPORTANCE_D4_ORBITS,
            "importance_restore_best": IMPORTANCE_RESTORE_BEST,
            "importance_candidate_sampler": IMPORTANCE_CANDIDATE_SAMPLER,
            "uniform_refresh_enabled": UNIFORM_REFRESH_ENABLED,
            "dirichlet_regularization_enabled": DIRICHLET_REGULARIZATION_ENABLED,
            "dirichlet_regularization_weight": DIRICHLET_REGULARIZATION_WEIGHT,
            "dirichlet_regularization_points": DIRICHLET_REGULARIZATION_POINTS,
            "dirichlet_regularization_d4": DIRICHLET_REGULARIZATION_D4,
            "dirichlet_regularization_sampler": DIRICHLET_REGULARIZATION_SAMPLER,
            "cone_aware_mode": CONE_AWARE_MODE,
            "cone_near_hole_width": CONE_NEAR_HOLE_WIDTH,
            "cone_feasibility_tol": CONE_FEASIBILITY_TOL,
            "cone_diagnostic_every": CONE_DIAGNOSTIC_EVERY,
            "physics_checkpoint": PHYSICS_CHECKPOINT,
            "physics_checkpoint_points": PHYSICS_CHECKPOINT_POINTS,
            "physics_checkpoint_every": PHYSICS_CHECKPOINT_EVERY,
            "physics_checkpoint_metric": PHYSICS_CHECKPOINT_METRIC,
            "physics_checkpoint_max_residual_mse": PHYSICS_CHECKPOINT_MAX_RESIDUAL_MSE,
            "physics_canonical_init": PHYSICS_CANONICAL_INIT,
            "physics_canonical_rcond": PHYSICS_CANONICAL_RCOND,
            "bounds": BOUNDS,
            "circles": CIRCLES,
            "official_ref": REF_FILENAME,
            "official_repo": official_repo_status(),
        },
        "metrics": {
            **final_metrics,
            "adam_final_loss": adam_final_loss,
            "adam_continue_final_loss": adam_continue_loss,
            "lm_final_loss": None if final_loss is None else float(final_loss),
            "final_loss": (
                float(final_loss)
                if final_loss is not None
                else (None if adam_final_loss is None else float(adam_final_loss))
            ),
        },
    }
    if protocol is not None:
        payload["protocol"] = protocol
    if lm_run is not None:
        payload["lm_blocks"] = {
            "global_iterations": lm_run["global_iterations"],
            "blocks": lm_run["blocks"],
            "refinements": lm_run["refinements"],
            "canonical_init": lm_run["canonical_init"],
            "dirichlet_regularization": lm_run["dirichlet_regularization"],
            "cone_aware": lm_run["cone_aware"],
        }
    if selection is not None:
        payload["selection"] = selection
        payload["terminal_metrics"] = terminal_metrics
        payload["metrics"]["lm_terminal_loss"] = (
            None if final_loss is None else float(final_loss)
        )
    if adam_stage_metrics is not None:
        payload["metrics"]["adam_stage_validation_l2re"] = adam_stage_metrics["validation_l2re"]
    if adam_continue_metrics is not None:
        payload["metrics"]["adam_continue_validation_l2re"] = adam_continue_metrics["validation_l2re"]
    summary_path = write_summary(SUMMARY_PATH, payload)
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage validation L2RE = {adam_stage_metrics['validation_l2re']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue validation L2RE = {adam_continue_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] validation L2RE = {final_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] boundary RMSE = {final_metrics['boundary_rmse']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    if selection is not None:
        print(
            f"[{CASE_NAME}] selected physics checkpoint iter={selection['selected_iteration']} "
            f"{selection['criterion']}={selection['selected_score']:.3e}"
        )
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            ref_xy, ref_u = load_reference_cloud(device=device, dtype=dtype)
            ref_pred = transformed_solution(ref_xy, seg_adapt.forward(ref_xy))
            ref_err = (ref_pred - ref_u).abs()

        x_np = ref_xy[:, 0].detach().cpu().numpy()
        y_np = ref_xy[:, 1].detach().cpu().numpy()
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, data, title in zip(
            axes,
            [ref_u, ref_pred, ref_err],
            ["Official Ref", "Model @ Ref Points", "|Error| @ Ref Points"],
        ):
            im = ax.scatter(
                x_np,
                y_np,
                c=data.reshape(-1).detach().cpu().numpy(),
                s=12,
                linewidths=0.0,
            )
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_xlim(BOUNDS[0], BOUNDS[1])
            ax.set_ylim(BOUNDS[2], BOUNDS[3])
            ax.set_aspect("equal", adjustable="box")
            fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "poisson2d_c_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
