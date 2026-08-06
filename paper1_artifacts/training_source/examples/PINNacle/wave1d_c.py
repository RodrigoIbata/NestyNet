# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from common import (
    clone_module_state,
    clone_rng_state,
    configure_runtime_caches,
    count_parameters,
    env_bool,
    env_float,
    env_int,
    mean_square_residual,
    restore_rng_state,
    run_adam_phase,
    select_device,
    validate_opt_schedule,
    write_summary,
)
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Wave1d-C"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_WAVE1D_C_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_WAVE1D_C_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_WAVE1D_C_NUM_SEGMENTS", 16)
MODEL_SCALE = env_float("PINNACLE_WAVE1D_C_MODEL_SCALE", 0.1)
MODEL_FAMILY = os.environ.get("PINNACLE_WAVE1D_C_MODEL_FAMILY", "single").strip().lower()
if MODEL_FAMILY not in {"single", "dual"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_MODEL_FAMILY="
        f"{MODEL_FAMILY!r}; expected 'single' or 'dual'."
    )
MODEL_BASE_NAME = os.environ.get("PINNACLE_WAVE1D_C_MODEL_BASE_NAME", "G_Model").strip()
if MODEL_BASE_NAME not in {"G_Model", "tJ_Model", "TanhMLP"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_MODEL_BASE_NAME="
        f"{MODEL_BASE_NAME!r}; expected 'G_Model', 'tJ_Model', or 'TanhMLP'."
    )
SEG_WIDTH = env_int("PINNACLE_WAVE1D_C_SEG_WIDTH", 0)
DUAL_MID_DIM = env_int("PINNACLE_WAVE1D_C_DUAL_MID_DIM", 4)
DUAL_STAGE0_NUM_SEGMENTS = env_int("PINNACLE_WAVE1D_C_DUAL_STAGE0_NUM_SEGMENTS", NUM_SEGMENTS)
DUAL_STAGE1_NUM_SEGMENTS = env_int("PINNACLE_WAVE1D_C_DUAL_STAGE1_NUM_SEGMENTS", NUM_SEGMENTS)
DUAL_STAGE0_SEG_WIDTH = env_int("PINNACLE_WAVE1D_C_DUAL_STAGE0_SEG_WIDTH", 1)
DUAL_STAGE1_SEG_WIDTH = env_int("PINNACLE_WAVE1D_C_DUAL_STAGE1_SEG_WIDTH", 1)
MLP_WIDTH = env_int("PINNACLE_WAVE1D_C_MLP_WIDTH", 100)
MLP_DEPTH = env_int("PINNACLE_WAVE1D_C_MLP_DEPTH", 3)
MLP_HARD_CONSTRAINT = env_bool("PINNACLE_WAVE1D_C_MLP_HARD_CONSTRAINT", False)
SEGMENTED_HARD_CONSTRAINT = env_bool("PINNACLE_WAVE1D_C_HARD_CONSTRAINT", False)
HARD_ENVELOPE = os.environ.get("PINNACLE_WAVE1D_C_HARD_ENVELOPE", "poly").strip().lower()
if HARD_ENVELOPE not in {"poly", "sinpi"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_HARD_ENVELOPE="
        f"{HARD_ENVELOPE!r}; expected 'poly' or 'sinpi'."
    )
MLP_ADAPTIVE_MODE = os.environ.get("PINNACLE_WAVE1D_C_MLP_ADAPTIVE_MODE", "none").strip().lower()
if MLP_ADAPTIVE_MODE not in {"none", "lra", "ntk"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_MLP_ADAPTIVE_MODE="
        f"{MLP_ADAPTIVE_MODE!r}; expected 'none', 'lra', or 'ntk'."
    )
MLP_ADAPTIVE_ALPHA = env_float("PINNACLE_WAVE1D_C_MLP_ADAPTIVE_ALPHA", 0.1)
MLP_ADAPTIVE_EVERY = env_int("PINNACLE_WAVE1D_C_MLP_ADAPTIVE_EVERY", 50)
LM_ADAPTIVE_MODE = os.environ.get("PINNACLE_WAVE1D_C_LM_ADAPTIVE_MODE", "none").strip().lower()
if LM_ADAPTIVE_MODE not in {"none", "lra", "ntk"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_LM_ADAPTIVE_MODE="
        f"{LM_ADAPTIVE_MODE!r}; expected 'none', 'lra', or 'ntk'."
    )
LM_ADAPTIVE_ALPHA = env_float("PINNACLE_WAVE1D_C_LM_ADAPTIVE_ALPHA", 0.1)
WAVE_SPEED = env_float("PINNACLE_WAVE1D_C_SPEED", 2.0)
MODE_A = env_int("PINNACLE_WAVE1D_C_MODE_A", 4)
N_COLLOCATION = env_int("PINNACLE_WAVE1D_C_COLL", 2048)
N_BC = env_int("PINNACLE_WAVE1D_C_N_BC", 256)
N_IC = env_int("PINNACLE_WAVE1D_C_N_IC", 256)
N_IV = env_int("PINNACLE_WAVE1D_C_N_IV", 256)
PDE_WEIGHT = env_float("PINNACLE_WAVE1D_C_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_WAVE1D_C_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_WAVE1D_C_IC_WEIGHT", 20.0)
IV_WEIGHT = env_float("PINNACLE_WAVE1D_C_IV_WEIGHT", 20.0)
STATIC_POINTS = env_bool("PINNACLE_WAVE1D_C_STATIC_POINTS", False)
PDE_COLL_SAMPLER = os.environ.get("PINNACLE_WAVE1D_C_COLL_SAMPLER", "uniform").strip().lower()
if PDE_COLL_SAMPLER not in {"uniform", "stratified_t"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_COLL_SAMPLER="
        f"{PDE_COLL_SAMPLER!r}; expected 'uniform' or 'stratified_t'."
    )
PDE_COLL_T_STRATA = env_int("PINNACLE_WAVE1D_C_COLL_T_STRATA", min(64, max(1, N_COLLOCATION)))
HARD_PDE_NORMALIZATION = os.environ.get("PINNACLE_WAVE1D_C_HARD_PDE_NORMALIZATION", "none").strip().lower()
if HARD_PDE_NORMALIZATION not in {"none", "coeff_l2"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_HARD_PDE_NORMALIZATION="
        f"{HARD_PDE_NORMALIZATION!r}; expected 'none' or 'coeff_l2'."
    )
HARD_PDE_NORM_FLOOR = env_float("PINNACLE_WAVE1D_C_HARD_PDE_NORM_FLOOR", 1.0)
HARD_PDE_NORM_EPS = env_float("PINNACLE_WAVE1D_C_HARD_PDE_NORM_EPS", 1.0e-12)
LM_STRATEGY = os.environ.get(
    "PINNACLE_WAVE1D_C_LM_STRATEGY",
    "matfree" if SEGMENTED_HARD_CONSTRAINT else "direct_solve",
).strip().lower()
if LM_STRATEGY not in {"direct_solve", "explicit", "matfree"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_LM_STRATEGY="
        f"{LM_STRATEGY!r}; expected 'direct_solve', 'explicit', or 'matfree'."
    )
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_WAVE1D_C_OPT_SCHEDULE",
    os.environ.get("PINNACLE_WAVE1D_C_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
if OPT_SCHEDULE in {"lm", "adam_lm", "adam_compare"}:
    if MODEL_BASE_NAME != "G_Model":
        raise ValueError(
            "Wave1d-C LM paths currently support MODEL_BASE_NAME='G_Model' only; "
            "tJ_Model still lacks the required Hessian parameter operators."
        )
if MODEL_BASE_NAME == "TanhMLP" and OPT_SCHEDULE != "adam":
    raise ValueError("Wave1d-C TanhMLP path currently supports OPT_SCHEDULE='adam' only.")
LM_EPOCHS = env_int("PINNACLE_WAVE1D_C_LM_EPOCHS", env_int("PINNACLE_WAVE1D_C_EPOCHS", 300))
ADAM_EPOCHS = env_int("PINNACLE_WAVE1D_C_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_WAVE1D_C_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_WAVE1D_C_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_WAVE1D_C_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_WAVE1D_C_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_WAVE1D_C_PRINT_EVERY", 25)
WARMUP_EPOCHS = env_int("PINNACLE_WAVE1D_C_WARMUP_EPOCHS", 0)
WARMUP_LR = env_float("PINNACLE_WAVE1D_C_WARMUP_LR", 1e-3)
WARMUP_WEIGHT_DECAY = env_float("PINNACLE_WAVE1D_C_WARMUP_WEIGHT_DECAY", 0.0)
WARMUP_PRINT_EVERY = env_int("PINNACLE_WAVE1D_C_WARMUP_PRINT_EVERY", max(1, PRINT_EVERY))
GRID_NX = env_int("PINNACLE_WAVE1D_C_GRID_NX", 192)
GRID_NT = env_int("PINNACLE_WAVE1D_C_GRID_NT", 96)
LOAD_PATH_RAW = os.environ.get("PINNACLE_WAVE1D_C_LOAD_PATH", "").strip()
SAVE_PATH_RAW = os.environ.get("PINNACLE_WAVE1D_C_SAVE_PATH", "").strip()
LOAD_PATH = Path(LOAD_PATH_RAW).expanduser().resolve() if LOAD_PATH_RAW else None
SAVE_PATH = Path(SAVE_PATH_RAW).expanduser().resolve() if SAVE_PATH_RAW else None
SUMMARY_PATH = EXAMPLE_DIR / "wave1d_c_summary.json"
RAW_INPUT_DIM = 2


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    return (
        torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        + 0.5 * torch.sin(float(MODE_A) * math.pi * x) * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )


def env_int_tuple(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.environ.get(name)
    if raw is None:
        return tuple(int(v) for v in default)
    items: list[int] = []
    for chunk in raw.replace(";", ",").split(","):
        piece = chunk.strip()
        if not piece:
            continue
        items.append(int(piece))
    return tuple(items) if items else tuple(int(v) for v in default)


def initial_displacement(x_ic: torch.Tensor) -> torch.Tensor:
    x = x_ic[:, 0:1]
    return torch.sin(math.pi * x) + 0.5 * torch.sin(float(MODE_A) * math.pi * x)


def initial_velocity(x_iv: torch.Tensor) -> torch.Tensor:
    return torch.zeros(x_iv.size(0), 1, device=x_iv.device, dtype=x_iv.dtype)


def initial_displacement_xx(x_ic: torch.Tensor) -> torch.Tensor:
    x = x_ic[:, 0:1]
    return (
        -(math.pi ** 2) * torch.sin(math.pi * x)
        - 0.5 * (float(MODE_A) * math.pi) ** 2 * torch.sin(float(MODE_A) * math.pi * x)
    )


def sample_wave_collocation_points(
    n: int,
    *,
    device: torch.device,
    dt: torch.dtype,
) -> torch.Tensor:
    n = int(n)
    if n <= 0:
        return torch.zeros(0, RAW_INPUT_DIM, device=device, dtype=dt)
    if PDE_COLL_SAMPLER == "uniform":
        return torch.rand(n, RAW_INPUT_DIM, device=device, dtype=dt)

    n_bins = min(max(1, int(PDE_COLL_T_STRATA)), n)
    counts = torch.full((n_bins,), n // n_bins, device=device, dtype=torch.long)
    counts[: n % n_bins] += 1
    parts: list[torch.Tensor] = []
    for bin_idx in range(n_bins):
        count = int(counts[bin_idx].item())
        if count <= 0:
            continue
        x = torch.rand(count, device=device, dtype=dt)
        t = (float(bin_idx) + torch.rand(count, device=device, dtype=dt)) / float(n_bins)
        parts.append(torch.stack([x, t], dim=1))
    return torch.cat(parts, dim=0)


def wave_sampler(n, Nx, dev, dt):
    del Nx
    return sample_wave_collocation_points(int(n), device=dev, dt=dt)


def boundary_points(n_time: int) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, int(n_time), device=torch.device("cpu"), dtype=torch.float64)
    left = torch.stack([torch.zeros_like(t), t], dim=1)
    right = torch.stack([torch.ones_like(t), t], dim=1)
    return torch.cat([left, right], dim=0)


BC_POINTS = boundary_points(max(2, N_BC // 2))
INPUT_FEATURE_MODE = os.environ.get("PINNACLE_WAVE1D_C_INPUT_FEATURES", "none").strip().lower()
if INPUT_FEATURE_MODE not in {"none", "harmonic"}:
    raise ValueError(
        "Unsupported PINNACLE_WAVE1D_C_INPUT_FEATURES="
        f"{INPUT_FEATURE_MODE!r}; expected 'none' or 'harmonic'."
    )
INPUT_INCLUDE_RAW = env_bool("PINNACLE_WAVE1D_C_INPUT_INCLUDE_RAW", True)
HARMONIC_MODES = env_int_tuple("PINNACLE_WAVE1D_C_HARMONIC_MODES", (1, MODE_A))
if any(int(mode) <= 0 for mode in HARMONIC_MODES):
    raise ValueError(
        "PINNACLE_WAVE1D_C_HARMONIC_MODES must contain positive integers only."
    )
if INPUT_FEATURE_MODE != "none" and not (
    OPT_SCHEDULE == "adam" and (MODEL_BASE_NAME == "TanhMLP" or SEGMENTED_HARD_CONSTRAINT)
):
    raise ValueError(
        "Wave1d-C harmonic input features currently support only autograd-safe Adam paths "
        "(TanhMLP Adam or segmented hard-constraint Adam)."
    )


def wave_input_features(x: torch.Tensor) -> torch.Tensor:
    if INPUT_FEATURE_MODE == "none":
        return x

    x_space = x[:, 0:1]
    t = x[:, 1:2]
    feats: list[torch.Tensor] = []
    if INPUT_INCLUDE_RAW:
        feats.extend([x_space, t])
    for mode in HARMONIC_MODES:
        angle_x = float(mode) * math.pi * x_space
        angle_t = float(mode) * math.pi * WAVE_SPEED * t
        feats.extend(
            [
                torch.sin(angle_x),
                torch.cos(angle_x),
                torch.sin(angle_t),
                torch.cos(angle_t),
            ]
        )
    return torch.cat(feats, dim=1)


def _model_nx_size() -> int:
    if MODEL_BASE_NAME == "tJ_Model":
        if INPUT_FEATURE_MODE != "none":
            raise ValueError("Wave1d-C tJ_Model path does not support harmonic input features.")
        # raw inputs are (x,t), but tJ_Model expands the first half into cos/sin features
        return 3
    if INPUT_FEATURE_MODE == "none":
        return RAW_INPUT_DIM
    return wave_input_features(torch.zeros(1, RAW_INPUT_DIM, device=device, dtype=dtype)).shape[1]


def _optional_seg_width(value: int) -> int | None:
    return None if int(value) <= 0 else int(value)


class TanhMLP(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, output_dim: int = 1):
        super().__init__()
        if int(depth) < 1:
            raise ValueError("PINNACLE_WAVE1D_C_MLP_DEPTH must be >= 1.")
        layers: list[nn.Module] = []
        in_dim = int(input_dim)
        hidden_dim = int(width)
        for _ in range(int(depth)):
            layers.append(nn.Linear(in_dim, hidden_dim, device=device, dtype=dtype))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, int(output_dim), device=device, dtype=dtype))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_kernel() -> torch.nn.Module:
    if MODEL_BASE_NAME == "TanhMLP":
        if MODEL_FAMILY != "single":
            raise ValueError("Wave1d-C TanhMLP currently supports MODEL_FAMILY='single' only.")
        return TanhMLP(RAW_INPUT_DIM, MLP_WIDTH, MLP_DEPTH).to(device).to(dtype)

    if MODEL_FAMILY == "single":
        base_model = nestynet.nets.NestyNet_Model(
            MODEL_BASE_NAME,
            1,
            _model_nx_size(),
            NUM_SEGMENTS,
            MODEL_SCALE,
            dtype,
            device,
            seg_width=_optional_seg_width(SEG_WIDTH),
        ).to(device).to(dtype)
        return nestynet.adaptors.SegmentedAdaptor(
            base_model,
            segments=torch.arange(NUM_SEGMENTS, device=device),
        ).to(device).to(dtype)

    if MODEL_BASE_NAME != "G_Model":
        raise ValueError("Dual Wave1d-C currently supports MODEL_BASE_NAME='G_Model' only.")

    stage0_model = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        DUAL_MID_DIM,
        _model_nx_size(),
        DUAL_STAGE0_NUM_SEGMENTS,
        MODEL_SCALE,
        dtype,
        device,
        seg_width=_optional_seg_width(DUAL_STAGE0_SEG_WIDTH),
    ).to(device).to(dtype)
    stage1_model = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        1,
        DUAL_MID_DIM,
        DUAL_STAGE1_NUM_SEGMENTS,
        MODEL_SCALE,
        dtype,
        device,
        seg_width=_optional_seg_width(DUAL_STAGE1_SEG_WIDTH),
    ).to(device).to(dtype)
    stage0_adapt = nestynet.adaptors.SegmentedAdaptor(
        stage0_model,
        segments=torch.arange(DUAL_STAGE0_NUM_SEGMENTS, device=device),
    )
    stage1_adapt = nestynet.adaptors.SegmentedAdaptor(
        stage1_model,
        segments=torch.arange(DUAL_STAGE1_NUM_SEGMENTS, device=device),
    )
    return nestynet.adaptors.DualSegmentedAdaptor(stage0_adapt, stage1_adapt).to(device).to(dtype)


model = build_kernel()
seg_adapt = model
if LOAD_PATH is not None:
    state = torch.load(LOAD_PATH, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)


def _is_dual_segmented_kernel(kernel: object) -> bool:
    return hasattr(kernel, "stage0") and hasattr(kernel, "stage1")


def _flatten_parameter_pieces(
    pieces: list[torch.Tensor],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if not pieces:
        return torch.zeros(0, device=device, dtype=dtype)
    return torch.cat([piece.reshape(-1) for piece in pieces])


def _ensure_base_global_map(base_model, segments: torch.Tensor) -> None:
    current = getattr(base_model, "all_global_map", None)
    if isinstance(current, torch.Tensor) and current.numel() > 0:
        return
    segs = torch.as_tensor(segments, device=segments.device, dtype=torch.long)
    block_size = max(1, int(segs.numel()))
    try:
        base_model.build_global_map_for_all_segments(segs, block_size)
    except TypeError:
        base_model.build_global_map_for_all_segments(segs, segment_block_size=block_size)


def _stage_full_tsop_size(base_model) -> int:
    a_pieces, b_pieces, c_pieces, k_pieces = base_model.get_parameters()
    return int(sum(piece.numel() for piece in [*a_pieces, *b_pieces, *c_pieces, *k_pieces]))


def _stage_active_tangent_sequence(
    base_model,
    v_stage_ostp: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    full_size = _stage_full_tsop_size(base_model)
    if full_size == 0:
        return []
    v_stage_tsop = ostp_to_tsop(v_stage_ostp.reshape(-1), base_model)

    tangents: list[torch.Tensor] = []
    if getattr(base_model, "a_fit", None) is not None and base_model.a_fit.numel() > 0:
        tangents.append(v_stage_tsop[base_model.a_fit_indices].view_as(base_model.a_fit))
    if getattr(base_model, "b_fit", None) is not None and base_model.b_fit.numel() > 0:
        tangents.append(v_stage_tsop[base_model.b_fit_indices].view_as(base_model.b_fit))
    if getattr(base_model, "c_fit", None) is not None and base_model.c_fit.numel() > 0:
        tangents.append(v_stage_tsop[base_model.c_fit_indices].view_as(base_model.c_fit))
    if getattr(base_model, "K_fit", None) is not None and base_model.K_fit.numel() > 0:
        tangents.append(v_stage_tsop[base_model.K_fit_indices].view_as(base_model.K_fit))
    return [tensor.to(device=device, dtype=dtype) for tensor in tangents]


def _stage_full_ostp_from_active_grads(
    base_model,
    active_grads: list[torch.Tensor],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    full_size = _stage_full_tsop_size(base_model)
    if full_size == 0:
        return torch.zeros(0, device=device, dtype=dtype)

    full_tsop = torch.zeros(full_size, device=device, dtype=dtype)
    idx = 0
    if getattr(base_model, "a_fit", None) is not None and base_model.a_fit.numel() > 0:
        full_tsop[base_model.a_fit_indices] = active_grads[idx].reshape(-1)
        idx += 1
    if getattr(base_model, "b_fit", None) is not None and base_model.b_fit.numel() > 0:
        full_tsop[base_model.b_fit_indices] = active_grads[idx].reshape(-1)
        idx += 1
    if getattr(base_model, "c_fit", None) is not None and base_model.c_fit.numel() > 0:
        full_tsop[base_model.c_fit_indices] = active_grads[idx].reshape(-1)
        idx += 1
    if getattr(base_model, "K_fit", None) is not None and base_model.K_fit.numel() > 0:
        full_tsop[base_model.K_fit_indices] = active_grads[idx].reshape(-1)
    return tsop_to_ostp(full_tsop, base_model)


def _dual_named_parameter_context(dual_kernel):
    stage0 = dual_kernel.stage0.base_model
    stage1 = dual_kernel.stage1.base_model
    kernel_device = next(dual_kernel.parameters()).device
    _ensure_base_global_map(
        stage0,
        dual_kernel.stage0._active_segments().to(device=kernel_device, dtype=torch.long),
    )
    _ensure_base_global_map(
        stage1,
        dual_kernel.stage1._active_segments().to(device=kernel_device, dtype=torch.long),
    )

    items = list(dual_kernel.named_parameters())
    names = [name for name, _ in items]
    primals = [param for _, param in items]
    ps0 = list(stage0.parameters())
    ps1 = list(stage1.parameters())
    id0 = {id(param) for param in ps0}
    id1 = {id(param) for param in ps1}
    return {
        "items": items,
        "names": names,
        "primals": primals,
        "ps0": ps0,
        "ps1": ps1,
        "id0": id0,
        "id1": id1,
        "stage0": stage0,
        "stage1": stage1,
    }


def _dual_ostp_tangent_to_named_tangents(
    dual_kernel,
    v: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[list[str], list[torch.Tensor], tuple[torch.Tensor, ...]]:
    ctx = _dual_named_parameter_context(dual_kernel)
    v = v.reshape(-1).to(dtype=dtype, device=device)

    full_p0 = int(getattr(dual_kernel, "P0", sum(param.numel() for param in ctx["ps0"])))
    full_p1 = int(getattr(dual_kernel, "P1", sum(param.numel() for param in ctx["ps1"])))
    if v.numel() != full_p0 + full_p1:
        raise RuntimeError(
            f"Wave1d dual grad JVP expected tangent size {full_p0 + full_p1}, got {v.numel()}."
        )

    stage0_tangents = _stage_active_tangent_sequence(
        ctx["stage0"],
        v[:full_p0],
        dtype=dtype,
        device=device,
    )
    stage1_tangents = _stage_active_tangent_sequence(
        ctx["stage1"],
        v[full_p0:],
        dtype=dtype,
        device=device,
    )

    tangents: list[torch.Tensor] = []
    c0 = 0
    c1 = 0
    for param in ctx["primals"]:
        if id(param) in ctx["id0"]:
            tangents.append(stage0_tangents[c0])
            c0 += 1
        elif id(param) in ctx["id1"]:
            tangents.append(stage1_tangents[c1])
            c1 += 1
        else:
            tangents.append(torch.zeros_like(param))

    if c0 != len(stage0_tangents) or c1 != len(stage1_tangents):
        raise RuntimeError("Wave1d dual tangent routing did not consume all stage tangents.")
    return ctx["names"], ctx["primals"], tuple(tangents)


def _dual_grad_tree_to_stage_major_ostp(dual_kernel, grad_tree: dict[str, torch.Tensor]) -> torch.Tensor:
    ctx = _dual_named_parameter_context(dual_kernel)
    dtype_local = ctx["primals"][0].dtype if ctx["primals"] else dtype
    device_local = ctx["primals"][0].device if ctx["primals"] else device

    g0_active: list[torch.Tensor] = []
    g1_active: list[torch.Tensor] = []
    for name, param in ctx["items"]:
        grad = grad_tree.get(name)
        if grad is None:
            grad = torch.zeros_like(param)
        if id(param) in ctx["id0"]:
            g0_active.append(grad)
        elif id(param) in ctx["id1"]:
            g1_active.append(grad)

    g0_ostp = _stage_full_ostp_from_active_grads(
        ctx["stage0"],
        g0_active,
        dtype=dtype_local,
        device=device_local,
    )
    g1_ostp = _stage_full_ostp_from_active_grads(
        ctx["stage1"],
        g1_active,
        dtype=dtype_local,
        device=device_local,
    )
    return torch.cat([g0_ostp, g1_ostp], dim=0)


def _dual_forward_grad_from_param_map(
    dual_kernel,
    param_map: dict[str, torch.Tensor],
    buffer_map: dict[str, torch.Tensor],
    x: torch.Tensor,
    *,
    out_dim: int | None,
) -> torch.Tensor:
    with torch.enable_grad():
        outputs = functional_call(dual_kernel, (param_map, buffer_map), (x,))
        if outputs.ndim == 1:
            outputs = outputs.unsqueeze(-1)
        if out_dim is not None:
            outputs = outputs[:, int(out_dim):int(out_dim) + 1]

        grad_cols: list[torch.Tensor] = []
        for idx in range(outputs.shape[1]):
            grad_x = torch.autograd.grad(
                outputs[:, idx].sum(),
                x,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grad_x is None:
                grad_x = torch.zeros_like(x)
            grad_cols.append(grad_x.unsqueeze(1))
        return torch.cat(grad_cols, dim=1)


def _dual_forward_grad_live(dual_kernel, x: torch.Tensor, *, out_dim: int | None) -> torch.Tensor:
    with torch.enable_grad():
        outputs = dual_kernel(x)
        if outputs.ndim == 1:
            outputs = outputs.unsqueeze(-1)
        if out_dim is not None:
            outputs = outputs[:, int(out_dim):int(out_dim) + 1]

        grad_cols: list[torch.Tensor] = []
        for idx in range(outputs.shape[1]):
            grad_x = torch.autograd.grad(
                outputs[:, idx].sum(),
                x,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grad_x is None:
                grad_x = torch.zeros_like(x)
            grad_cols.append(grad_x.unsqueeze(1))
        return torch.cat(grad_cols, dim=1)


def _dual_grad_autograd_jvp_from_cache(dual_kernel, cache, v: torch.Tensor, out_dim=None) -> torch.Tensor:
    x = cache["x"].detach().clone().requires_grad_(True)
    names, primals, tangents = _dual_ostp_tangent_to_named_tangents(
        dual_kernel,
        v,
        dtype=x.dtype,
        device=x.device,
    )
    buffer_map = {name: buf.detach() for name, buf in dual_kernel.named_buffers()}

    def grad_params(*params):
        param_map = {name: param for name, param in zip(names, params)}
        return _dual_forward_grad_from_param_map(
            dual_kernel,
            param_map,
            buffer_map,
            x,
            out_dim=out_dim,
        )

    _, grad_jvp = torch.autograd.functional.jvp(
        grad_params,
        tuple(primals),
        tangents,
        create_graph=False,
        strict=False,
    )
    return grad_jvp


def _dual_grad_autograd_vjp_from_cache(dual_kernel, cache, W: torch.Tensor, out_dim=None) -> torch.Tensor:
    x = cache["x"].detach().clone().requires_grad_(True)
    W = W.to(device=x.device, dtype=x.dtype)
    grad_tensor = _dual_forward_grad_live(dual_kernel, x, out_dim=out_dim)
    scalar = (W * grad_tensor).sum()
    items = list(dual_kernel.named_parameters())
    trainable_items = [(name, param) for name, param in items if param.requires_grad]
    if not trainable_items or not scalar.requires_grad:
        grad_tree = {name: torch.zeros_like(param) for name, param in items}
        return _dual_grad_tree_to_stage_major_ostp(dual_kernel, grad_tree).unsqueeze(0)

    grads = torch.autograd.grad(
        scalar,
        tuple(param for _, param in trainable_items),
        allow_unused=True,
    )
    grad_tree = {name: torch.zeros_like(param) for name, param in items}
    for (name, param), grad in zip(trainable_items, grads):
        grad_tree[name] = grad if grad is not None else torch.zeros_like(param)
    return _dual_grad_tree_to_stage_major_ostp(dual_kernel, grad_tree).unsqueeze(0)


def uses_segmented_kernel() -> bool:
    return MODEL_BASE_NAME in {"G_Model", "tJ_Model"}


def uses_tanh_mlp() -> bool:
    return MODEL_BASE_NAME == "TanhMLP"


def uses_hard_constraint() -> bool:
    return bool(SEGMENTED_HARD_CONSTRAINT or (uses_tanh_mlp() and MLP_HARD_CONSTRAINT))


def uses_autograd_wave_adam() -> bool:
    return bool(uses_tanh_mlp() or SEGMENTED_HARD_CONSTRAINT)


def hard_constraint_envelope(x: torch.Tensor) -> torch.Tensor:
    return hard_constraint_terms(x)["env"]


def hard_constraint_terms(x: torch.Tensor) -> dict[str, torch.Tensor]:
    x_space = x[:, 0:1]
    t = x[:, 1:2]
    t_sq = t.square()

    if HARD_ENVELOPE == "poly":
        env = x_space * (1.0 - x_space) * t_sq
        env_x = (1.0 - 2.0 * x_space) * t_sq
        env_xx = -2.0 * t_sq
        env_t = 2.0 * x_space * (1.0 - x_space) * t
        env_tt = 2.0 * x_space * (1.0 - x_space)
        return {
            "env": env,
            "env_x": env_x,
            "env_xx": env_xx,
            "env_t": env_t,
            "env_tt": env_tt,
        }

    sin_pi_x = torch.sin(math.pi * x_space)
    cos_pi_x = torch.cos(math.pi * x_space)
    env = sin_pi_x * t_sq
    env_x = math.pi * cos_pi_x * t_sq
    env_xx = -(math.pi ** 2) * sin_pi_x * t_sq
    env_t = 2.0 * sin_pi_x * t
    env_tt = 2.0 * sin_pi_x
    return {
        "env": env,
        "env_x": env_x,
        "env_xx": env_xx,
        "env_t": env_t,
        "env_tt": env_tt,
    }


def hard_pde_normalization_terms(x: torch.Tensor) -> dict[str, torch.Tensor]:
    env_terms = hard_constraint_terms(x)
    env = env_terms["env"]
    alpha = env_terms["env_tt"] - (WAVE_SPEED ** 2) * env_terms["env_xx"]
    beta_x = -2.0 * (WAVE_SPEED ** 2) * env_terms["env_x"]
    beta_t = 2.0 * env_terms["env_t"]
    const = -(WAVE_SPEED ** 2) * initial_displacement_xx(x)

    if HARD_PDE_NORMALIZATION == "none":
        scale = torch.ones_like(alpha)
        inv_scale = torch.ones_like(alpha)
    else:
        scale_sq = const.square() + alpha.square() + beta_x.square() + beta_t.square() + env.square()
        scale = torch.sqrt(scale_sq + float(HARD_PDE_NORM_EPS))
        if float(HARD_PDE_NORM_FLOOR) > 0.0:
            scale = torch.clamp(scale, min=float(HARD_PDE_NORM_FLOOR))
        inv_scale = scale.reciprocal()

    return {
        "env": env,
        "alpha": alpha,
        "beta_x": beta_x,
        "beta_t": beta_t,
        "const": const,
        "scale": scale,
        "inv_scale": inv_scale,
    }


def model_forward(x: torch.Tensor) -> torch.Tensor:
    raw = seg_adapt.forward(wave_input_features(x))
    if uses_hard_constraint():
        return initial_displacement(x) + hard_constraint_envelope(x) * raw
    return raw


def mlp_grad(x: torch.Tensor) -> torch.Tensor:
    x_req = x.detach().clone().requires_grad_(True)
    u = model_forward(x_req)
    grad = torch.autograd.grad(u.sum(), x_req, create_graph=True)[0]
    return grad.unsqueeze(1)


def mlp_hessian_diag(x: torch.Tensor) -> torch.Tensor:
    x_req = x.detach().clone().requires_grad_(True)
    u = model_forward(x_req)
    grad = torch.autograd.grad(u.sum(), x_req, create_graph=True)[0]
    u_xx = torch.autograd.grad(grad[:, 0].sum(), x_req, create_graph=True)[0][:, 0]
    u_tt = torch.autograd.grad(grad[:, 1].sum(), x_req, create_graph=True)[0][:, 1]
    H = torch.zeros(x_req.size(0), 1, 2, 2, device=x_req.device, dtype=x_req.dtype)
    H[:, 0, 0, 0] = u_xx
    H[:, 0, 1, 1] = u_tt
    return H


_AUTOGRAD_STATIC_POINTS: dict[str, torch.Tensor] | None = None
_AUTOGRAD_STATIC_WARMUP_POINTS: dict[str, torch.Tensor] | None = None


def _clone_point_dict(points: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in points.items()}


def _build_training_points() -> dict[str, torch.Tensor]:
    x_pde = sample_wave_collocation_points(N_COLLOCATION, device=device, dt=dtype)

    t_bc = torch.rand(max(1, N_BC // 2), device=device, dtype=dtype)
    left = torch.stack([torch.zeros_like(t_bc), t_bc], dim=1)
    right = torch.stack([torch.ones_like(t_bc), t_bc], dim=1)
    x_bc = torch.cat([left, right], dim=0)

    x_ic = torch.rand(N_IC, RAW_INPUT_DIM, device=device, dtype=dtype)
    x_ic[:, 1] = 0.0

    x_iv = torch.rand(N_IV, RAW_INPUT_DIM, device=device, dtype=dtype)
    x_iv[:, 1] = 0.0
    return {"pde": x_pde, "bc": x_bc, "ic": x_ic, "iv": x_iv}


def sample_tanh_training_points() -> dict[str, torch.Tensor]:
    global _AUTOGRAD_STATIC_POINTS
    if not STATIC_POINTS:
        return _build_training_points()
    if _AUTOGRAD_STATIC_POINTS is None:
        _AUTOGRAD_STATIC_POINTS = _build_training_points()
    return _clone_point_dict(_AUTOGRAD_STATIC_POINTS)


def wave_tanh_block_losses(points: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    x_pde = points["pde"].detach().clone().requires_grad_(True)
    u_pde = model_forward(x_pde)
    grad_pde = torch.autograd.grad(u_pde.sum(), x_pde, create_graph=True)[0]
    u_xx = torch.autograd.grad(grad_pde[:, 0].sum(), x_pde, create_graph=True)[0][:, 0:1]
    u_tt = torch.autograd.grad(grad_pde[:, 1].sum(), x_pde, create_graph=True)[0][:, 1:2]
    pde_res = u_tt - (WAVE_SPEED ** 2) * u_xx

    if uses_hard_constraint():
        inv_scale = hard_pde_normalization_terms(x_pde)["inv_scale"]
        return {"pde": mean_square_residual(inv_scale * pde_res)}

    losses = {"pde": mean_square_residual(pde_res)}

    x_bc = points["bc"]
    x_ic = points["ic"]
    x_iv = points["iv"].detach().clone().requires_grad_(True)

    losses["bc"] = mean_square_residual(model_forward(x_bc) - exact_solution(x_bc))
    losses["ic"] = mean_square_residual(model_forward(x_ic) - initial_displacement(x_ic))

    u_iv = model_forward(x_iv)
    grad_iv = torch.autograd.grad(u_iv.sum(), x_iv, create_graph=True)[0][:, 1:2]
    losses["iv"] = mean_square_residual(grad_iv - initial_velocity(x_iv))
    return losses


def _grad_norm_sq(loss: torch.Tensor, params: list[torch.nn.Parameter], *, retain_graph: bool) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.square().sum().detach().item())
    return max(total, 1e-30)


def _grad_abs_stats(loss: torch.Tensor, params: list[torch.nn.Parameter], *, retain_graph: bool) -> tuple[float, float]:
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    max_abs = 0.0
    sum_abs = 0.0
    count = 0
    for grad in grads:
        if grad is None:
            continue
        g_abs = grad.detach().abs()
        max_abs = max(max_abs, float(g_abs.max().item()))
        sum_abs += float(g_abs.sum().item())
        count += int(g_abs.numel())
    mean_abs = sum_abs / max(count, 1)
    return max(max_abs, 1e-30), max(mean_abs, 1e-30)


def update_adaptive_weights(
    *,
    losses: dict[str, torch.Tensor],
    weights: dict[str, float],
    params: list[torch.nn.Parameter],
) -> dict[str, float]:
    if MLP_ADAPTIVE_MODE == "none" or MLP_HARD_CONSTRAINT or len(losses) <= 1:
        return dict(weights)

    updated = dict(weights)
    if MLP_ADAPTIVE_MODE == "lra":
        pde_max, _ = _grad_abs_stats(losses["pde"], params, retain_graph=True)
        for key in ("bc", "ic", "iv"):
            if key not in losses:
                continue
            _, mean_abs = _grad_abs_stats(losses[key], params, retain_graph=True)
            lam_hat = pde_max / mean_abs
            updated[key] = (1.0 - MLP_ADAPTIVE_ALPHA) * updated[key] + MLP_ADAPTIVE_ALPHA * lam_hat
        return updated

    boundary_keys = [key for key in ("bc", "ic", "iv") if key in losses]
    boundary_loss = sum(losses[key] for key in boundary_keys)
    grad_r = _grad_norm_sq(losses["pde"], params, retain_graph=True)
    grad_b = _grad_norm_sq(boundary_loss, params, retain_graph=True)
    updated["pde"] = (grad_r + grad_b) / grad_r
    boundary_weight = (grad_r + grad_b) / grad_b
    for key in boundary_keys:
        updated[key] = boundary_weight
    return updated


def run_tanh_mlp_adam_phase(
    params: list[torch.nn.Parameter],
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    print_every: int,
    log_prefix: str,
) -> tuple[float | None, float, dict[str, float]]:
    if int(epochs) <= 0:
        return None, 0.0, {}
    optimizer = torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    if MLP_HARD_CONSTRAINT:
        weights = {"pde": 1.0}
    else:
        weights = {
            "pde": float(PDE_WEIGHT),
            "bc": float(BC_WEIGHT),
            "ic": float(IC_WEIGHT),
            "iv": float(IV_WEIGHT),
        }
    last_loss: float | None = None
    t0 = time.perf_counter()
    for epoch in range(int(epochs)):
        optimizer.zero_grad(set_to_none=True)
        points = sample_tanh_training_points()
        losses = wave_tanh_block_losses(points)
        if epoch % max(1, MLP_ADAPTIVE_EVERY) == 0:
            weights = update_adaptive_weights(losses=losses, weights=weights, params=params)
        total_loss = sum(float(weights[key]) * losses[key] for key in losses)
        total_loss.backward()
        optimizer.step()
        last_loss = float(total_loss.detach().item())
        if epoch % max(1, int(print_every)) == 0:
            weights_str = ", ".join(f"{key}={weights[key]:.2e}" for key in sorted(weights))
            print(f"[{log_prefix}] {epoch:5d}  loss = {last_loss:.3e}  weights: {weights_str}")
    return last_loss, time.perf_counter() - t0, weights


def sample_constraint_warmup_points() -> dict[str, torch.Tensor]:
    global _AUTOGRAD_STATIC_WARMUP_POINTS
    if STATIC_POINTS and _AUTOGRAD_STATIC_WARMUP_POINTS is not None:
        return _clone_point_dict(_AUTOGRAD_STATIC_WARMUP_POINTS)

    t_bc = torch.rand(max(1, N_BC // 2), device=device, dtype=dtype)
    left = torch.stack([torch.zeros_like(t_bc), t_bc], dim=1)
    right = torch.stack([torch.ones_like(t_bc), t_bc], dim=1)
    x_bc = torch.cat([left, right], dim=0)

    x_ic = torch.rand(max(1, N_IC), RAW_INPUT_DIM, device=device, dtype=dtype)
    x_ic[:, 1] = 0.0

    x_iv = torch.rand(max(1, N_IV), RAW_INPUT_DIM, device=device, dtype=dtype)
    x_iv[:, 1] = 0.0
    points = {"bc": x_bc, "ic": x_ic, "iv": x_iv}
    if STATIC_POINTS:
        _AUTOGRAD_STATIC_WARMUP_POINTS = points
    return _clone_point_dict(points)


def wave_constraint_warmup_losses(points: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    if N_BC > 0 and BC_WEIGHT != 0.0:
        x_bc = points["bc"]
        losses["bc"] = mean_square_residual(model_forward(x_bc) - exact_solution(x_bc))
    if N_IC > 0 and IC_WEIGHT != 0.0:
        x_ic = points["ic"]
        losses["ic"] = mean_square_residual(model_forward(x_ic) - initial_displacement(x_ic))
    if N_IV > 0 and IV_WEIGHT != 0.0:
        x_iv = points["iv"].detach().clone().requires_grad_(True)
        u_iv = model_forward(x_iv)
        grad_iv = torch.autograd.grad(u_iv.sum(), x_iv, create_graph=True)[0][:, 1:2]
        losses["iv"] = mean_square_residual(grad_iv - initial_velocity(x_iv))
    return losses


def run_constraint_warmup(
    params: list[torch.nn.Parameter],
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    print_every: int,
    log_prefix: str,
) -> tuple[float | None, float]:
    if int(epochs) <= 0:
        return None, 0.0
    optimizer = torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    weights = {
        "bc": float(BC_WEIGHT),
        "ic": float(IC_WEIGHT),
        "iv": float(IV_WEIGHT),
    }
    last_loss: float | None = None
    t0 = time.perf_counter()
    for epoch in range(int(epochs)):
        optimizer.zero_grad(set_to_none=True)
        losses = wave_constraint_warmup_losses(sample_constraint_warmup_points())
        if not losses:
            break
        total_loss = sum(float(weights[key]) * losses[key] for key in losses)
        total_loss.backward()
        optimizer.step()
        last_loss = float(total_loss.detach().item())
        if epoch % max(1, int(print_every)) == 0:
            print(f"[{log_prefix}] {epoch:5d}  loss = {last_loss:.3e}")
    return last_loss, time.perf_counter() - t0


class Wave1DAdamMLPProvider(nn.Module):
    def __init__(self):
        super().__init__()
        self.dtype = dtype

    @property
    def n_params(self) -> int:
        return count_parameters(model)

    @property
    def n_outputs(self) -> int:
        return 1

    def blocks(self):
        return [None]

    def pre_block(self, block, *, theta=None):
        del block, theta
        return None

    def prepare_epoch(self, epoch: int, *, device):
        del epoch
        x_pde = sample_wave_collocation_points(N_COLLOCATION, device=device, dt=dtype)
        self._xpde = x_pde

        t_bc = torch.rand(max(1, N_BC // 2), device=device, dtype=dtype)
        left = torch.stack([torch.zeros_like(t_bc), t_bc], dim=1)
        right = torch.stack([torch.ones_like(t_bc), t_bc], dim=1)
        self._xbc = torch.cat([left, right], dim=0)

        x_ic = torch.rand(N_IC, RAW_INPUT_DIM, device=device, dtype=dtype)
        x_ic[:, 1] = 0.0
        self._xic = x_ic

        x_iv = torch.rand(N_IV, RAW_INPUT_DIM, device=device, dtype=dtype)
        x_iv[:, 1] = 0.0
        self._xiv = x_iv

    def build_cache(self, data, *, device=None, dtype=None, requires_grad=False):
        del data, device, dtype, requires_grad
        return {}

    def residuals(self, cache, _unused, track_grad=True):
        del cache, _unused, track_grad

        x_pde = self._xpde.detach().clone().requires_grad_(True)
        u_pde = model_forward(x_pde)
        grad_pde = torch.autograd.grad(u_pde.sum(), x_pde, create_graph=True)[0]
        u_xx = torch.autograd.grad(grad_pde[:, 0].sum(), x_pde, create_graph=True)[0][:, 0:1]
        u_tt = torch.autograd.grad(grad_pde[:, 1].sum(), x_pde, create_graph=True)[0][:, 1:2]
        r_pde = PDE_WEIGHT * (u_tt - (WAVE_SPEED ** 2) * u_xx)

        x_bc = self._xbc
        r_bc = BC_WEIGHT * (model_forward(x_bc) - exact_solution(x_bc))

        x_ic = self._xic
        r_ic = IC_WEIGHT * (model_forward(x_ic) - initial_displacement(x_ic))

        x_iv = self._xiv.detach().clone().requires_grad_(True)
        u_iv = model_forward(x_iv)
        grad_iv = torch.autograd.grad(u_iv.sum(), x_iv, create_graph=True)[0][:, 1:2]
        r_iv = IV_WEIGHT * (grad_iv - initial_velocity(x_iv))

        return torch.cat(
            [
                r_pde.reshape(-1),
                r_bc.reshape(-1),
                r_ic.reshape(-1),
                r_iv.reshape(-1),
            ]
        )

    def jvp(self, theta, v, cache):
        del theta, v, cache
        raise RuntimeError("Wave1d-C TanhMLP Adam provider does not support LM JVPs.")

    def vjp(self, theta, w, cache):
        del theta, w, cache
        raise RuntimeError("Wave1d-C TanhMLP Adam provider does not support LM VJPs.")

    def dense_jacobian(self, theta, cache):
        del theta, cache
        return None

    def dense_hessian(self, theta, cache):
        del theta, cache
        return None


class Wave1DProvider(nestynet.adaptors.TimePDESegmentedAdaptor):
    def __init__(
        self,
        kernel,
        *,
        c: float,
        n_ic_points: int,
        iv_weight: float,
        n_iv: int,
        input_dim: int,
        time_axis: int = 1,
        static_points: bool = False,
        **kw,
    ):
        super().__init__(kernel, time_axis=time_axis, **kw)
        self.c = float(c)
        self.n_ic_points = int(n_ic_points)
        self.iv_weight = float(iv_weight)
        self.n_iv = int(n_iv)
        self.input_dim = int(input_dim)
        self.static_points = bool(static_points)
        self._static_points_ready = False
        self._xiv = None
        self.skip_jac_sanity = True

    def ic_target(self, x_ic):
        return initial_displacement(x_ic)

    def iv_target(self, x_iv):
        return initial_velocity(x_iv)

    def prepare_epoch(self, epoch: int, *, device):
        if self.static_points and self._static_points_ready:
            return
        super().prepare_epoch(epoch, device=device)
        if self.ic_weight > 0.0:
            x_ic = torch.rand(self.n_ic_points, self.input_dim, device=device, dtype=self.dtype)
            x_ic[..., self.time_axis] = 0.0
            self._xic = x_ic
        if self.iv_weight > 0.0:
            x_iv = torch.rand(self.n_iv, self.input_dim, device=device, dtype=self.dtype)
            x_iv[..., self.time_axis] = 0.0
            self._xiv = x_iv
        else:
            self._xiv = None
        if self.static_points:
            self._static_points_ready = True

    def pde_residual(self, x, mc):
        H = self.Kern.grad_grad(x)
        u_xx = H[:, :, 0, 0]
        u_tt = H[:, :, self.time_axis, self.time_axis]
        return u_tt - (self.c ** 2) * u_xx

    def bc_target(self, x_bc):
        return exact_solution(x_bc)

    def build_cache(self, data=None, segments=None, **kw):
        base = super().build_cache(data, segments, **kw)
        self._set_wave_projection(base["model_cache_pde"])
        if self.iv_weight > 0.0 and self._xiv is not None:
            x_iv = self._xiv
            y_iv = self.iv_target(x_iv)
            mc_iv = self._get_model_cache(x_iv, segments=segments, y=y_iv)
            try:
                grad_iv = self.Kern._get("grad_from_cache")(mc_iv)
            except Exception:
                grad_iv = self.Kern.grad(x_iv)
            u_t_iv = grad_iv[..., self.time_axis]
            r_iv = u_t_iv - y_iv
            base["r"] = torch.cat([base["r"], self.iv_weight * r_iv.reshape(-1)])
            base["model_cache_iv"] = mc_iv
            base["n_iv"] = int(r_iv.numel())
        else:
            base["model_cache_iv"] = None
            base["n_iv"] = 0
        return base

    def _set_wave_projection(self, mc):
        x = mc["x"]
        w = torch.zeros(
            x.size(0),
            1,
            self.input_dim,
            self.input_dim,
            device=x.device,
            dtype=x.dtype,
        )
        w[..., 0, 0] = -(self.c ** 2)
        w[..., self.time_axis, self.time_axis] = w[..., self.time_axis, self.time_axis] + 1.0
        mc["trace_projection"] = w

    def _uses_trace_projection_fastpath(self) -> bool:
        target = getattr(self.Kern, "target", None)
        return callable(getattr(target, "grad_grad_trace_analytic_Hessian_from_cache", None))

    @staticmethod
    def _collapse_diag_shape(d):
        if torch.is_tensor(d) and d.ndim == 2 and d.size(0) == 1:
            return d[0].contiguous()
        return d

    @staticmethod
    def _collapse_dense_shape(h):
        if torch.is_tensor(h) and h.ndim == 3 and h.size(0) == 1:
            return h[0].contiguous()
        return h

    def _pde_diag_exact(self, mc, out_dim=None):
        if self._uses_trace_projection_fastpath():
            return self._collapse_diag_shape(self.Kern.tr_Hdiag(mc, out_dim))
        fn = self.Kern._get("grad_grad_analytic_Hessian_diag_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1d provider requires grad_grad_analytic_Hessian_diag_from_cache for PDE rows.")
        mc_weighted = dict(mc)
        mc_weighted["sample_weights"] = mc["trace_projection"]
        return self._collapse_diag_shape(fn(mc_weighted, out_dim))

    def _pde_dense_exact(self, mc, out_dim=None):
        if self._uses_trace_projection_fastpath():
            return self._collapse_dense_shape(self.Kern.tr_H(mc, out_dim))
        fn = self.Kern._get("grad_grad_analytic_Hessian_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1d provider requires grad_grad_analytic_Hessian_from_cache for PDE rows.")
        mc_weighted = dict(mc)
        mc_weighted["sample_weights"] = mc["trace_projection"]
        return self._collapse_dense_shape(fn(mc_weighted, out_dim))

    def _iv_rows_jvp(self, mc, v, out_dim=None):
        g = self._grad_jvp(mc, v, out_dim)
        if g.ndim == 2:
            return g[:, self.time_axis:self.time_axis + 1]
        j_iv = g[..., self.time_axis]
        if j_iv.ndim == 1:
            return j_iv.unsqueeze(-1)
        if j_iv.ndim > 2:
            return j_iv.reshape(-1, j_iv.shape[-1])
        return j_iv

    def _iv_diag(self, mc, out_dim=None):
        p_total = int(self.num_parameters())
        dev = self._param_device()
        dtype_local = mc["x"].dtype
        d = torch.empty(p_total, device=dev, dtype=dtype_local)
        v = torch.zeros(p_total, device=dev, dtype=dtype_local)
        for p_idx in range(p_total):
            v.zero_()
            v[p_idx] = 1.0
            jv = self._iv_rows_jvp(mc, v, out_dim=out_dim).reshape(-1)
            d[p_idx] = (jv * jv).sum()
        return d

    def _iv_dense(self, mc, out_dim=None):
        p_total = int(self.num_parameters())
        dev = self._param_device()
        dtype_local = mc["x"].dtype
        cols = []
        v = torch.zeros(p_total, device=dev, dtype=dtype_local)
        for p_idx in range(p_total):
            v.zero_()
            v[p_idx] = 1.0
            cols.append(self._iv_rows_jvp(mc, v, out_dim=out_dim).reshape(-1))
        j = torch.stack(cols, dim=1)
        return j.t().matmul(j).contiguous()

    def _grad_vjp(self, mc, W, out_dim=None):
        dual_kernel = getattr(self.Kern, "target", None)
        if _is_dual_segmented_kernel(dual_kernel):
            return _dual_grad_autograd_vjp_from_cache(dual_kernel, mc, W, out_dim=out_dim)
        fn = self.Kern._get("grad_analytic_vjp_from_cache")
        if callable(fn):
            return fn(mc, W, out_dim=out_dim)
        raise RuntimeError("Wave1d provider requires grad_analytic_vjp_from_cache for velocity IC.")

    def _grad_jvp(self, mc, v, out_dim=None):
        dual_kernel = getattr(self.Kern, "target", None)
        if _is_dual_segmented_kernel(dual_kernel):
            return _dual_grad_autograd_jvp_from_cache(dual_kernel, mc, v, out_dim=out_dim)
        fn = self.Kern._get("grad_analytic_jvp_from_cache")
        if callable(fn):
            return fn(mc, v, out_dim=out_dim)
        raise RuntimeError("Wave1d provider requires grad_analytic_jvp_from_cache for velocity IC.")

    def _pde_vjp(self, mc, w, out_dim=None):
        fn = self.Kern._get("grad_grad_analytic_vjp_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1d provider requires grad_grad_analytic_vjp_from_cache for PDE rows.")
        W = torch.zeros(
            w.size(0),
            w.size(1),
            self.input_dim,
            self.input_dim,
            device=w.device,
            dtype=w.dtype,
        )
        W[..., 0, 0] = -(self.c ** 2) * w
        W[..., self.time_axis, self.time_axis] = W[..., self.time_axis, self.time_axis] + w
        return fn(mc, W, out_dim=out_dim)

    def _pde_jvp(self, mc, v, out_dim=None):
        fn = self.Kern._get("grad_grad_analytic_jvp_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1d provider requires grad_grad_analytic_jvp_from_cache for PDE rows.")
        H = fn(mc, v, out_dim)
        if H.ndim == 4:
            return H[:, :, self.time_axis, self.time_axis] - (self.c ** 2) * H[:, :, 0, 0]
        if H.ndim == 3:
            return (H[:, self.time_axis, self.time_axis] - (self.c ** 2) * H[:, 0, 0]).unsqueeze(-1)
        if H.ndim == 2:
            return H
        raise RuntimeError(f"Unexpected Wave1d PDE JVP Hessian shape {tuple(H.shape)}")

    def vjp(self, cache, w, out_dim=None, **kw):
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        n_ic = int(cache.get("n_ic", 0))
        n_iv = int(cache.get("n_iv", 0))
        flat = w.reshape(-1)
        n_base = n_pde + n_bc + n_ic
        if flat.numel() not in {n_base, n_base + n_iv}:
            raise RuntimeError(
                f"Wave1d vjp: unexpected weight length {flat.numel()} "
                f"(expected {n_base} or {n_base + n_iv})."
            )
        base_len = n_pde + n_bc
        g = torch.zeros(
            1,
            int(self.num_parameters()),
            device=cache["x"].device,
            dtype=cache["x"].dtype,
        )
        if n_base > 0 and self._uses_trace_projection_fastpath():
            g = g + super().vjp(cache, flat[:n_base], out_dim=out_dim, **kw)
        elif n_base > 0:
            base_len = n_pde + n_bc
            if n_pde > 0:
                w_pde = flat[:n_pde].view(Bp, Op)
                g = g + self.pde_weight * self._pde_vjp(cache["model_cache_pde"], w_pde, out_dim)
            if n_bc > 0:
                w_bc = flat[n_pde:base_len].view(Bb, Ob)
                g = g - self.bc_weight * self.Kern._get("analytic_vjp_from_cache")(cache["model_cache_bc"], w_bc, out_dim)
            if n_ic > 0 and self.ic_weight != 0.0:
                w_ic = flat[base_len:n_base].view(cache["_xic"].size(0), cache["O"])
                g = g - self.ic_weight * self.Kern._get("analytic_vjp_from_cache")(cache["model_cache_ic"], w_ic, out_dim)
        if n_iv > 0 and flat.numel() == n_base + n_iv:
            w_iv = flat[n_base:].view(cache["model_cache_iv"]["x"].size(0), cache["O"])
            W = torch.zeros(
                w_iv.size(0),
                w_iv.size(1),
                self.input_dim,
                device=w_iv.device,
                dtype=w_iv.dtype,
            )
            W[..., self.time_axis] = self.iv_weight * w_iv
            g = g + self._grad_vjp(cache["model_cache_iv"], W, out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1
        if self._uses_trace_projection_fastpath():
            j = super().jvp(cache, v, out_dim=out_dim, **kw)
        else:
            j_pde = self._pde_jvp(cache["model_cache_pde"], v, out_dim)
            if j_pde.ndim == 1:
                j = (self.pde_weight * j_pde).unsqueeze(-1)
            else:
                j = self.pde_weight * j_pde
            mc_bc = cache.get("model_cache_bc", None)
            if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0:
                g_bc = self.Kern._get("analytic_jvp_from_cache")(mc_bc, v, out_dim)
                if g_bc.ndim == 1:
                    g_bc = g_bc.unsqueeze(-1)
                j = torch.cat([j, -self.bc_weight * g_bc], dim=0)
            mc_ic = cache.get("model_cache_ic", None)
            if mc_ic is not None and self.ic_weight != 0.0:
                g_ic = self.Kern._get("analytic_jvp_from_cache")(mc_ic, v, out_dim)
                if g_ic.ndim == 1:
                    g_ic = g_ic.unsqueeze(-1)
                j = torch.cat([j, -self.ic_weight * g_ic], dim=0)
        n_iv = int(cache.get("n_iv", 0))
        if n_iv == 0 or self.iv_weight == 0.0:
            return j

        j_iv = self._iv_rows_jvp(cache["model_cache_iv"], v, out_dim=out_dim)
        if j_iv.shape[-1] == 1 and ny > 1:
            j_iv = j_iv.expand(j_iv.shape[0], ny)
        return torch.cat([j, self.iv_weight * j_iv], dim=0)

    def diag(self, cache, out_dim=None, **kw):
        d = (self.pde_weight ** 2) * self._pde_diag_exact(cache["model_cache_pde"], out_dim=out_dim)
        mc_bc = cache.get("model_cache_bc", None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0:
            d = d + (self.bc_weight ** 2) * self._collapse_diag_shape(
                self.Kern._get("analytic_Hessian_diag_from_cache")(mc_bc, out_dim)
            )
        mc_ic = cache.get("model_cache_ic", None)
        if mc_ic is not None and self.ic_weight != 0.0:
            d = d + (self.ic_weight ** 2) * self._collapse_diag_shape(
                self.Kern._get("analytic_Hessian_diag_from_cache")(mc_ic, out_dim)
            )
        if int(cache.get("n_iv", 0)) > 0 and self.iv_weight != 0.0:
            d = d + (self.iv_weight ** 2) * self._iv_diag(cache["model_cache_iv"], out_dim=out_dim)
        return d

    def dense(self, cache, out_dim=None, **kw):
        h = (self.pde_weight ** 2) * self._pde_dense_exact(cache["model_cache_pde"], out_dim=out_dim)
        mc_bc = cache.get("model_cache_bc", None)
        if mc_bc is not None and self.bc_weight != 0.0 and mc_bc["f"].numel() > 0:
            h = h + (self.bc_weight ** 2) * self._collapse_dense_shape(
                self.Kern._get("analytic_Hessian_from_cache")(mc_bc, out_dim)
            )
        mc_ic = cache.get("model_cache_ic", None)
        if mc_ic is not None and self.ic_weight != 0.0:
            h = h + (self.ic_weight ** 2) * self._collapse_dense_shape(
                self.Kern._get("analytic_Hessian_from_cache")(mc_ic, out_dim)
            )
        if int(cache.get("n_iv", 0)) > 0 and self.iv_weight != 0.0:
            h = h + (self.iv_weight ** 2) * self._iv_dense(cache["model_cache_iv"], out_dim=out_dim)
        return h


class Wave1DHardConstraintProvider(nestynet.adaptors.PDESegmentedAdaptor):
    def __init__(
        self,
        kernel,
        *,
        c: float,
        n_collocation: int,
        input_dim: int,
        time_axis: int = 1,
        static_points: bool = False,
        **kw,
    ):
        super().__init__(
            kernel,
            n_collocation=n_collocation,
            n_bc=0,
            bc_points=None,
            pde_weight=1.0,
            bc_weight=0.0,
            **kw,
        )
        self.c = float(c)
        self.input_dim = int(input_dim)
        self.time_axis = int(time_axis)
        self.static_points = bool(static_points)
        self._static_points_ready = False
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        if self.static_points and self._static_points_ready:
            return
        super().prepare_epoch(epoch, device=device)
        if self.static_points:
            self._static_points_ready = True

    def _trace_projection(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.zeros(
            x.size(0),
            1,
            self.input_dim,
            self.input_dim,
            device=x.device,
            dtype=x.dtype,
        )
        w[..., 0, 0] = -(self.c ** 2)
        w[..., self.time_axis, self.time_axis] = 1.0
        return w

    @staticmethod
    def _canon_value_rows(J: torch.Tensor, B: int, O: int) -> torch.Tensor:
        if J.ndim == 2 and J.shape[0] == B:
            return J.unsqueeze(1)
        if J.ndim == 3 and J.shape[:2] == (B, O):
            return J
        raise RuntimeError(f"Unexpected value-row Jacobian shape {tuple(J.shape)} for B={B}, O={O}.")

    @staticmethod
    def _canon_grad_rows(J: torch.Tensor, B: int, O: int, Nx: int) -> torch.Tensor:
        if J.ndim == 3 and J.shape[:2] == (B, Nx):
            return J.unsqueeze(1)
        if J.ndim == 4 and J.shape[:3] == (B, O, Nx):
            return J
        raise RuntimeError(
            f"Unexpected gradient-row Jacobian shape {tuple(J.shape)} for B={B}, O={O}, Nx={Nx}."
        )

    @staticmethod
    def _canon_coeff_rows(value: torch.Tensor, B: int, O: int, *, name: str) -> torch.Tensor:
        if value.ndim == 1 and value.shape[0] == B:
            return value.unsqueeze(1).expand(B, O)
        if value.ndim == 2 and value.shape[0] == B:
            if value.shape[1] == O:
                return value
            if value.shape[1] == 1:
                return value.expand(B, O)
        raise RuntimeError(
            f"Unexpected coefficient shape {tuple(value.shape)} for {name} with B={B}, O={O}."
        )

    @staticmethod
    def _is_cache_sensitive(name: str) -> bool:
        return isinstance(name, str) and name.endswith("_from_cache")

    def _find_kernel_hook(self, name: str):
        target = getattr(self.Kern, "target", None)
        base = getattr(self.Kern, "base", None)
        for obj in (target, base):
            if obj is None:
                continue
            if obj is base and target is not None and target is not base and self._is_cache_sensitive(name):
                continue
            fn = getattr(obj, name, None)
            if callable(fn):
                return fn
        return None

    def _value_rows(self, mc, out_dim=None) -> torch.Tensor:
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(mc["O"])

        fn = self._find_kernel_hook("analytic_jacobian_from_cache")
        if callable(fn):
            return self._canon_value_rows(fn(mc, out_dim=out_dim), B, O)

        jac_fn = self._find_kernel_hook("jacobian")
        if callable(jac_fn):
            try:
                J = jac_fn(mc, out_dim=out_dim)
            except TypeError:
                J = jac_fn(mc)
                if out_dim is not None and J.ndim == 3:
                    o = int(out_dim)
                    J = J[:, o:o + 1, :]
            return self._canon_value_rows(J, B, O)

        raise NotImplementedError("Wave1d hard-constraint provider requires value-row Jacobian assembly.")

    def _grad_rows(self, mc, out_dim=None) -> torch.Tensor:
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(mc["O"])
        Nx = int(self.input_dim)

        fn = self._find_kernel_hook("grad_analytic_jacobian_from_cache")
        if callable(fn):
            return self._canon_grad_rows(fn(mc, out_dim=out_dim), B, O, Nx)

        grad_jac_fn = self._find_kernel_hook("grad_analytic_jacobian")
        if callable(grad_jac_fn):
            seg = mc.get("segments", None)
            x = mc["x"]
            try:
                J = grad_jac_fn(x, segments=seg)
            except TypeError:
                J = grad_jac_fn(x, seg) if seg is not None else grad_jac_fn(x)
            if out_dim is not None and J.ndim == 4:
                o = int(out_dim)
                J = J[:, o:o + 1, :, :]
            return self._canon_grad_rows(J, B, O, Nx)

        raise NotImplementedError("Wave1d hard-constraint provider requires gradient-row Jacobian assembly.")

    def _trace_rows(self, mc, out_dim=None) -> torch.Tensor:
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(mc["O"])

        fn = self._find_kernel_hook("_projected_trace_row_jacobian_from_cache")
        if callable(fn):
            return self._canon_value_rows(fn(mc, out_dim=out_dim), B, O)

        raise NotImplementedError("Wave1d hard-constraint provider requires projected-trace row assembly.")

    def _exact_row_jacobian(self, cache, out_dim=None) -> torch.Tensor:
        mc = cache["model_cache_pde"]
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(cache["O"])

        J_u = self._value_rows(mc, out_dim=out_dim)
        J_g = self._grad_rows(mc, out_dim=out_dim)
        J_tau = self._trace_rows(mc, out_dim=out_dim)

        alpha = self._canon_coeff_rows(mc["hard_alpha"], B, O, name="hard_alpha")
        beta_x = self._canon_coeff_rows(mc["hard_beta_x"], B, O, name="hard_beta_x")
        beta_t = self._canon_coeff_rows(mc["hard_beta_t"], B, O, name="hard_beta_t")
        env = self._canon_coeff_rows(mc["hard_env"], B, O, name="hard_env")
        inv_scale = self._canon_coeff_rows(mc["hard_inv_scale"], B, O, name="hard_inv_scale")

        rows = inv_scale.unsqueeze(-1) * (
            alpha.unsqueeze(-1) * J_u
            + beta_x.unsqueeze(-1) * J_g[:, :, 0, :]
            + beta_t.unsqueeze(-1) * J_g[:, :, self.time_axis, :]
            + env.unsqueeze(-1) * J_tau
        )
        return rows.reshape(B * O, -1).contiguous()

    def _grad_jvp(self, mc, v, out_dim=None):
        dual_kernel = getattr(self.Kern, "target", None)
        if _is_dual_segmented_kernel(dual_kernel):
            return _dual_grad_autograd_jvp_from_cache(dual_kernel, mc, v, out_dim=out_dim)
        fn = self.Kern._get("grad_analytic_jvp_from_cache")
        if callable(fn):
            return fn(mc, v, out_dim=out_dim)
        raise RuntimeError("Wave1d hard-constraint provider requires grad_analytic_jvp_from_cache.")

    def _grad_vjp(self, mc, W, out_dim=None):
        dual_kernel = getattr(self.Kern, "target", None)
        if _is_dual_segmented_kernel(dual_kernel):
            return _dual_grad_autograd_vjp_from_cache(dual_kernel, mc, W, out_dim=out_dim)
        fn = self.Kern._get("grad_analytic_vjp_from_cache")
        if callable(fn):
            return fn(mc, W, out_dim=out_dim)
        raise RuntimeError("Wave1d hard-constraint provider requires grad_analytic_vjp_from_cache.")

    def _pde_jvp(self, mc, v, out_dim=None):
        fn = self.Kern._get("grad_grad_analytic_jvp_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1d hard-constraint provider requires grad_grad_analytic_jvp_from_cache.")
        H = fn(mc, v, out_dim)
        if H.ndim == 4:
            return H[:, :, self.time_axis, self.time_axis] - (self.c ** 2) * H[:, :, 0, 0]
        if H.ndim == 3:
            return (H[:, self.time_axis, self.time_axis] - (self.c ** 2) * H[:, 0, 0]).unsqueeze(-1)
        if H.ndim == 2:
            return H
        raise RuntimeError(f"Unexpected Wave1d hard-constraint PDE JVP shape {tuple(H.shape)}")

    def _pde_vjp(self, mc, w, out_dim=None):
        fn = self.Kern._get("grad_grad_analytic_vjp_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1d hard-constraint provider requires grad_grad_analytic_vjp_from_cache.")
        W = torch.zeros(
            w.size(0),
            w.size(1),
            self.input_dim,
            self.input_dim,
            device=w.device,
            dtype=w.dtype,
        )
        W[..., 0, 0] = -(self.c ** 2) * w
        W[..., self.time_axis, self.time_axis] = w
        return fn(mc, W, out_dim=out_dim)

    @staticmethod
    def _collapse_value_shape(value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 1:
            return value.unsqueeze(-1)
        return value

    @staticmethod
    def _collapse_grad_shape(value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 2:
            return value.unsqueeze(1)
        return value

    def pde_residual(self, x, mc):
        mc["trace_projection"] = self._trace_projection(x)
        raw_v = self._collapse_value_shape(mc["f"])
        grad_fn = self.Kern._get("grad_from_cache")
        raw_grad = grad_fn(mc) if callable(grad_fn) else self.Kern.grad(x)
        raw_grad = self._collapse_grad_shape(raw_grad)
        raw_hess = self.Kern.grad_grad(x)
        if raw_hess.ndim == 3:
            raw_hess = raw_hess.unsqueeze(1)
        raw_pde = raw_hess[:, :, self.time_axis, self.time_axis] - (self.c ** 2) * raw_hess[:, :, 0, 0]

        pde_terms = hard_pde_normalization_terms(x)
        env = pde_terms["env"]
        alpha = pde_terms["alpha"]
        beta_x = pde_terms["beta_x"]
        beta_t = pde_terms["beta_t"]
        const = pde_terms["const"]
        inv_scale = pde_terms["inv_scale"]
        scale = pde_terms["scale"]

        mc["hard_env"] = env
        mc["hard_alpha"] = alpha
        mc["hard_beta_x"] = beta_x
        mc["hard_beta_t"] = beta_t
        mc["hard_const"] = const
        mc["hard_scale"] = scale
        mc["hard_inv_scale"] = inv_scale

        raw_residual = (
            const
            + alpha * raw_v
            + beta_x * raw_grad[:, :, 0]
            + beta_t * raw_grad[:, :, self.time_axis]
            + env * raw_pde
        )
        return inv_scale * raw_residual

    def vjp(self, cache, w, out_dim=None, **kw):
        flat = w.reshape(-1)
        n_pde = int(cache.get("n_pde", 0))
        if flat.numel() != n_pde:
            raise RuntimeError(
                f"Wave1d hard-constraint vjp expected {n_pde} PDE weights, got {flat.numel()}."
            )
        mc = cache["model_cache_pde"]
        w_pde = flat.view(mc["x"].size(0), cache["O"])
        w_scaled = mc["hard_inv_scale"] * w_pde
        g = self.Kern._get("analytic_vjp_from_cache")(mc, mc["hard_alpha"] * w_scaled, out_dim=out_dim)
        W = torch.zeros(
            w_pde.size(0),
            w_pde.size(1),
            self.input_dim,
            device=w_pde.device,
            dtype=w_pde.dtype,
        )
        W[..., 0] = mc["hard_beta_x"] * w_scaled
        W[..., self.time_axis] = mc["hard_beta_t"] * w_scaled
        g = g + self._grad_vjp(mc, W, out_dim=out_dim)
        g = g + self._pde_vjp(mc, mc["hard_env"] * w_scaled, out_dim=out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        mc = cache["model_cache_pde"]
        j_val = self._collapse_value_shape(self.Kern._get("analytic_jvp_from_cache")(mc, v, out_dim))
        j_grad = self._collapse_grad_shape(self._grad_jvp(mc, v, out_dim))
        j_pde = self._collapse_value_shape(self._pde_jvp(mc, v, out_dim))
        return mc["hard_inv_scale"] * (
            mc["hard_alpha"] * j_val
            + mc["hard_beta_x"] * j_grad[:, :, 0]
            + mc["hard_beta_t"] * j_grad[:, :, self.time_axis]
            + mc["hard_env"] * j_pde
        )

    def diag(self, cache, out_dim=None, **kw):
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
            return (rows * rows).sum(dim=0).contiguous()
        except NotImplementedError:
            if self._prefer_row_vjp_assembly(cache):
                return self._diag_by_rows_vjp(cache, out_dim=out_dim)
            return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
            return rows.t().matmul(rows).contiguous()
        except NotImplementedError:
            if self._prefer_row_vjp_assembly(cache):
                return self._dense_by_rows_vjp(cache, out_dim=out_dim)
            return self._dense_by_jvp(cache, out_dim)


class Wave1DGroupedProvider:
    def __init__(self, base_provider: Wave1DProvider, group_name: str, epoch_state: dict[str, int | None]):
        self.base_provider = base_provider
        self.group_name = str(group_name)
        self._epoch_state = epoch_state
        self.base_model = base_provider.base_model
        self.model = getattr(base_provider, "model", None)
        self.Kern = base_provider.Kern
        self.uses_dataloader = bool(getattr(base_provider, "uses_dataloader", False))
        self.skip_jac_sanity = True
        self._params_relocated_to_owner = bool(getattr(base_provider, "_params_relocated_to_owner", False))

    def __getattr__(self, name):
        return getattr(self.base_provider, name)

    def parameters(self, *args, **kwargs):
        return self.base_provider.parameters(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        return self.base_provider.named_parameters(*args, **kwargs)

    def base_models(self):
        return [self.base_model]

    def requests_primary(self, bm):
        fn = getattr(self.base_provider, "requests_primary", None)
        return bool(fn(bm)) if callable(fn) else False

    def output_major(self, bm):
        fn = getattr(self.base_provider, "output_major", None)
        return bool(fn(bm)) if callable(fn) else False

    def num_parameters(self):
        return int(self.base_provider.num_parameters())

    def _param_device(self):
        return self.base_provider._param_device()

    def prepare_epoch(self, epoch: int, *, device):
        if self._epoch_state.get("epoch", None) != int(epoch):
            self.base_provider.prepare_epoch(epoch, device=device)
            self._epoch_state["epoch"] = int(epoch)

    def pre_block(self, *args, **kwargs):
        fn = getattr(self.base_provider, "pre_block", None)
        if callable(fn):
            return fn(*args, **kwargs)
        return None

    def blocks(self, *args, **kwargs):
        for blk in self.base_provider.blocks(*args, **kwargs):
            if isinstance(blk, dict):
                out = dict(blk)
                out["owner"] = id(self)
                yield out
                continue
            yield {
                "segments": getattr(blk, "segments", None),
                "global_map": getattr(blk, "global_map", None),
                "analytic_map": getattr(blk, "analytic_map", None),
                "dimension_map": getattr(blk, "dimension_map", None),
                "param_mask": getattr(blk, "param_mask", None),
                "linear_mask": getattr(blk, "linear_mask", None),
                "owner": id(self),
                "weight": float(getattr(blk, "weight", 1.0) or 1.0),
            }

    def _group_bounds(self, cache: dict[str, torch.Tensor | int | None]) -> tuple[int, int]:
        n_pde = int(cache.get("n_pde", 0) or 0)
        n_bc = int(cache.get("n_bc", 0) or 0)
        n_ic = int(cache.get("n_ic", 0) or 0)
        n_iv = int(cache.get("n_iv", 0) or 0)
        if self.group_name == "pde":
            return 0, n_pde
        if self.group_name == "bc":
            return n_pde, n_pde + n_bc
        if self.group_name == "ic":
            start = n_pde + n_bc
            return start, start + n_ic
        if self.group_name == "iv":
            start = n_pde + n_bc + n_ic
            return start, start + n_iv
        raise ValueError(f"Unsupported Wave1D group {self.group_name!r}.")

    @staticmethod
    def _slice_rows(tensor: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        if tensor.ndim == 0:
            return tensor
        return tensor[start:stop]

    def build_cache(self, data=None, segments=None, **kw):
        cache = dict(self.base_provider.build_cache(data, segments=segments, **kw))
        start, stop = self._group_bounds(cache)
        cache["group_name"] = self.group_name
        cache["group_start"] = int(start)
        cache["group_stop"] = int(stop)
        cache["group_n_rows"] = int(max(0, stop - start))
        cache["r_group"] = self._slice_rows(cache["r"], start, stop)
        return cache

    def residuals(self, cache, data=None, track_grad=False):
        r = cache["r_group"]
        return r if track_grad else r.detach()

    def residuals_lm(self, _p_unused, _model_unused, data, track_grad=False):
        cache = self.build_cache(data)
        return self.residuals(cache, data, track_grad=track_grad)

    def _apply_row_weight(self, cache, values: torch.Tensor) -> torch.Tensor:
        w_rows = cache.get("row_weight", None)
        w_alpha = cache.get("row_weight_scalar", None)
        if w_rows is not None:
            return w_rows * values
        if w_alpha is not None:
            return float(w_alpha) * values
        return values

    def vjp(self, cache, w, out_dim=None, **kw):
        flat = w.reshape(-1)
        start = int(cache["group_start"])
        stop = int(cache["group_stop"])
        total = int(cache["r"].numel())
        full = torch.zeros(total, device=flat.device, dtype=flat.dtype)
        full[start:stop] = flat
        return self.base_provider.vjp(cache, full, out_dim=out_dim, **kw)

    def jvp(self, cache, v, out_dim=None, **kw):
        full = self.base_provider.jvp(cache, v, out_dim=out_dim, **kw)
        return self._slice_rows(full, int(cache["group_start"]), int(cache["group_stop"]))

    def _diag_by_jvp(self, cache, out_dim=None):
        p_total = int(self.num_parameters())
        dev = self._param_device()
        dtype_local = cache["y"].dtype if "y" in cache else torch.float64
        d = torch.empty(p_total, device=dev, dtype=dtype_local)
        v = torch.zeros(p_total, device=dev, dtype=dtype_local)
        for p_idx in range(p_total):
            v.zero_()
            v[p_idx] = 1.0
            jv = self.jvp(cache, v, out_dim=out_dim).reshape(-1)
            weighted = self._apply_row_weight(cache, jv)
            d[p_idx] = (jv * weighted).sum()
        return d

    def _dense_by_jvp(self, cache, out_dim=None):
        p_total = int(self.num_parameters())
        dev = self._param_device()
        dtype_local = cache["y"].dtype if "y" in cache else torch.float64
        h = torch.empty(p_total, p_total, device=dev, dtype=dtype_local)
        v = torch.zeros(p_total, device=dev, dtype=dtype_local)
        for p_idx in range(p_total):
            v.zero_()
            v[p_idx] = 1.0
            jv = self.jvp(cache, v, out_dim=out_dim)
            weighted = self._apply_row_weight(cache, jv)
            h[:, p_idx] = self.vjp(cache, weighted, out_dim=out_dim).reshape(-1)
        return h

    def diag(self, cache, out_dim=None, **kw):
        return self._diag_by_jvp(cache, out_dim=out_dim)

    def dense(self, cache, out_dim=None, **kw):
        return self._dense_by_jvp(cache, out_dim=out_dim)


def _wave_group_provider_state(opt) -> dict[str, object]:
    state = getattr(opt, "_wave1d_group_provider_state", None)
    if state is not None:
        return state

    shared_epoch_state: dict[str, int | None] = {"epoch": None}
    shared_provider = Wave1DProvider(
        seg_adapt,
        c=WAVE_SPEED,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        bc_points=BC_POINTS,
        n_ic_points=N_IC,
        n_iv=N_IV,
        input_dim=RAW_INPUT_DIM,
        iv_weight=1.0 if N_IV > 0 else 0.0,
        pde_weight=1.0,
        bc_weight=1.0 if N_BC > 0 else 0.0,
        ic_weight=1.0 if N_IC > 0 else 0.0,
        sampler=wave_sampler,
        dtype=dtype,
        static_points=STATIC_POINTS,
    ).to(device)
    providers = {
        "pde": Wave1DGroupedProvider(shared_provider, "pde", shared_epoch_state),
        "bc": Wave1DGroupedProvider(shared_provider, "bc", shared_epoch_state),
        "ic": Wave1DGroupedProvider(shared_provider, "ic", shared_epoch_state),
        "iv": Wave1DGroupedProvider(shared_provider, "iv", shared_epoch_state),
    }
    state = {"shared_provider": shared_provider, "providers": providers}
    setattr(opt, "_wave1d_group_provider_state", state)
    return state


def _wave_group_module_factory(group_name: str, role: str, base_weight: float):
    def _factory(opt):
        state = _wave_group_provider_state(opt)
        provider = state["providers"][group_name]
        rm = nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=None,
            device=device,
            weight=float(base_weight),
        )
        rm.adaptive_role = str(role)
        rm.adaptive_label = str(group_name)
        rm.adaptive_base_weight = float(base_weight)
        rm.adaptive_weight = 1.0
        return rm

    return _factory


def wave_lm_factories():
    if LM_ADAPTIVE_MODE == "none" or not uses_segmented_kernel() or SEGMENTED_HARD_CONSTRAINT:
        return [wave_factory]

    factories = [_wave_group_module_factory("pde", "pde", PDE_WEIGHT)]
    if N_BC > 0 and BC_WEIGHT != 0.0:
        factories.append(_wave_group_module_factory("bc", "constraint", BC_WEIGHT))
    if N_IC > 0 and IC_WEIGHT != 0.0:
        factories.append(_wave_group_module_factory("ic", "constraint", IC_WEIGHT))
    if N_IV > 0 and IV_WEIGHT != 0.0:
        factories.append(_wave_group_module_factory("iv", "constraint", IV_WEIGHT))
    return factories


def wave_factory(_optim):
    if not uses_segmented_kernel():
        provider = Wave1DAdamMLPProvider().to(device)
        return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)
    if SEGMENTED_HARD_CONSTRAINT:
        provider = Wave1DHardConstraintProvider(
            seg_adapt,
            c=WAVE_SPEED,
            n_collocation=N_COLLOCATION,
            input_dim=RAW_INPUT_DIM,
            sampler=wave_sampler,
            dtype=dtype,
            static_points=STATIC_POINTS,
        ).to(device)
        return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)
    provider = Wave1DProvider(
        seg_adapt,
        c=WAVE_SPEED,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        bc_points=BC_POINTS,
        n_ic_points=N_IC,
        n_iv=N_IV,
        input_dim=RAW_INPUT_DIM,
        iv_weight=IV_WEIGHT,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        sampler=wave_sampler,
        dtype=dtype,
        static_points=STATIC_POINTS,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def evaluate_metrics(*, xt: torch.Tensor, x_line: torch.Tensor) -> dict[str, float | dict[str, float]]:
    u_true = exact_solution(xt)
    u_pred = model_forward(xt)
    grid_l2re = relative_l2_error(u_pred, u_true)
    grid_rmse = rmse(u_pred, u_true)

    if uses_segmented_kernel() and not uses_hard_constraint():
        H = seg_adapt.grad_grad(xt)
    else:
        H = mlp_hessian_diag(xt)
    r_dense = H[:, :, 1, 1] - (WAVE_SPEED ** 2) * H[:, :, 0, 0]
    res_stats = residual_summary(r_dense)

    t_slices = [0.0, 0.25, 0.50, 0.75, 1.0]
    l2re_by_time: dict[str, float] = {}
    for t_snap in t_slices:
        xt_line = torch.stack([x_line, torch.full_like(x_line, float(t_snap))], dim=1)
        l2re_by_time[f"{t_snap:.2f}"] = relative_l2_error(model_forward(xt_line), exact_solution(xt_line))

    xt_ic = torch.stack([x_line, torch.zeros_like(x_line)], dim=1)
    u0_rmse = rmse(model_forward(xt_ic), initial_displacement(xt_ic))
    if uses_segmented_kernel() and not uses_hard_constraint():
        grad_ic = seg_adapt.grad(xt_ic)
    else:
        grad_ic = mlp_grad(xt_ic)
    ut0_rmse = rmse(grad_ic[:, 0:1, 1], initial_velocity(xt_ic))

    return {
        "grid_l2re": grid_l2re,
        "grid_rmse": grid_rmse,
        "u0_rmse": u0_rmse,
        "ut0_rmse": ut0_rmse,
        "l2re_by_time": l2re_by_time,
        "residual": res_stats,
    }


def main() -> int:
    params = list(model.parameters())
    t0 = time.perf_counter()
    residual_module = None if uses_tanh_mlp() else wave_factory(None)
    x = torch.linspace(0.0, 1.0, GRID_NX, device=device, dtype=dtype)
    t = torch.linspace(0.0, 1.0, GRID_NT, device=device, dtype=dtype)
    X, T = torch.meshgrid(x, t, indexing="ij")
    xt = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)

    adam_final_loss = None
    adam_stage_metrics = None
    adam_continue_loss = None
    adam_continue_metrics = None
    adam_prefix_optimizer_state = None
    tanh_adaptive_weights: dict[str, float] | None = None
    warmup_loss = None
    warmup_wall_s = 0.0
    protocol = None
    if WARMUP_EPOCHS > 0:
        warmup_loss, warmup_wall_s = run_constraint_warmup(
            params,
            epochs=WARMUP_EPOCHS,
            lr=WARMUP_LR,
            weight_decay=WARMUP_WEIGHT_DECAY,
            print_every=WARMUP_PRINT_EVERY,
            log_prefix=f"{CASE_NAME} warmup",
        )
    if OPT_SCHEDULE in {"adam", "adam_lm", "adam_compare"}:
        if uses_autograd_wave_adam():
            adam_final_loss, adam_wall_s, tanh_adaptive_weights = run_tanh_mlp_adam_phase(
                params,
                epochs=ADAM_EPOCHS,
                lr=ADAM_LR,
                weight_decay=ADAM_WEIGHT_DECAY,
                print_every=ADAM_PRINT_EVERY,
                log_prefix=f"{CASE_NAME} Adam",
            )
        else:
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
        adam_stage_metrics = evaluate_metrics(xt=xt, x_line=x)
    else:
        adam_wall_s = 0.0

    final_loss = None
    lm_wall_s = 0.0
    lm_optim = None
    if OPT_SCHEDULE in {"lm", "adam_lm"} and LM_EPOCHS > 0:
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy=LM_STRATEGY,
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
            adaptive_group_weights=LM_ADAPTIVE_MODE,
            adaptive_group_alpha=LM_ADAPTIVE_ALPHA,
        )
        lm_t0 = time.perf_counter()
        lm_optim = Predictive_LM_Optimizer(params, wave_lm_factories(), cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = lm_optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME}] {epoch:5d}  chi2 = {final_loss:.3e}")
            if lm_optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0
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
        adam_continue_metrics = evaluate_metrics(xt=xt, x_line=x)

        model.load_state_dict(fork_state)
        restore_rng_state(fork_rng_state)
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy=LM_STRATEGY,
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
            adaptive_group_weights=LM_ADAPTIVE_MODE,
            adaptive_group_alpha=LM_ADAPTIVE_ALPHA,
        )
        lm_t0 = time.perf_counter()
        lm_optim = Predictive_LM_Optimizer(params, wave_lm_factories(), cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = lm_optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {final_loss:.3e}")
            if lm_optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    wall_s = time.perf_counter() - t0
    final_metrics = evaluate_metrics(xt=xt, x_line=x)
    if OPT_SCHEDULE == "adam_compare":
        protocol = {
            "kind": "adam_continue_vs_adam_lm",
            "primary_metric_name": "grid_l2re",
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
        "fidelity": "official_wave1d",
        "device": str(device),
        "seed": env_int("PINNACLE_WAVE1D_C_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "model_family": MODEL_FAMILY,
            "model_base_name": MODEL_BASE_NAME,
            "hard_constraint": uses_hard_constraint(),
            "hard_envelope": HARD_ENVELOPE,
            "input_features": INPUT_FEATURE_MODE,
            "input_include_raw": INPUT_INCLUDE_RAW,
            "harmonic_modes": list(HARMONIC_MODES),
            "num_segments": NUM_SEGMENTS,
            "seg_width": _optional_seg_width(SEG_WIDTH),
            "mlp_width": MLP_WIDTH,
            "mlp_depth": MLP_DEPTH,
            "mlp_hard_constraint": MLP_HARD_CONSTRAINT,
            "mlp_adaptive_mode": MLP_ADAPTIVE_MODE,
            "mlp_adaptive_alpha": MLP_ADAPTIVE_ALPHA,
            "mlp_adaptive_every": MLP_ADAPTIVE_EVERY,
            "lm_adaptive_mode": LM_ADAPTIVE_MODE,
            "lm_adaptive_alpha": LM_ADAPTIVE_ALPHA,
            "model_scale": MODEL_SCALE,
            "wave_speed": WAVE_SPEED,
            "mode_a": MODE_A,
            "static_points": STATIC_POINTS,
            "coll_sampler": PDE_COLL_SAMPLER,
            "coll_t_strata": PDE_COLL_T_STRATA,
            "hard_pde_normalization": HARD_PDE_NORMALIZATION,
            "hard_pde_norm_floor": HARD_PDE_NORM_FLOOR,
            "hard_pde_norm_eps": HARD_PDE_NORM_EPS,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "n_iv": N_IV,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "iv_weight": IV_WEIGHT,
            "optimizer_schedule": OPT_SCHEDULE,
            "adam_epochs": ADAM_EPOCHS,
            "adam_compare_epochs": ADAM_COMPARE_EPOCHS,
            "adam_lr": ADAM_LR,
            "adam_weight_decay": ADAM_WEIGHT_DECAY,
            "lm_epochs": LM_EPOCHS,
            "lm_strategy": LM_STRATEGY,
            "warmup_epochs": WARMUP_EPOCHS,
            "warmup_lr": WARMUP_LR,
            "warmup_weight_decay": WARMUP_WEIGHT_DECAY,
        },
        "metrics": {
            **final_metrics,
            "adam_final_loss": adam_final_loss,
            "adam_continue_final_loss": adam_continue_loss,
            "warmup_final_loss": warmup_loss,
            "warmup_wall_s": warmup_wall_s,
            "lm_final_loss": None if final_loss is None else float(final_loss),
            "final_loss": (
                float(final_loss)
                if final_loss is not None
                else (None if adam_final_loss is None else float(adam_final_loss))
            ),
        },
    }
    if tanh_adaptive_weights is not None:
        payload["metrics"]["final_adaptive_weights"] = tanh_adaptive_weights
    if lm_optim is not None and LM_ADAPTIVE_MODE != "none":
        snapshot = lm_optim.state.get("adaptive_group_effective_weights_snapshot", None)
        if snapshot is not None:
            payload["metrics"]["final_lm_adaptive_weights"] = snapshot
    if protocol is not None:
        payload["protocol"] = protocol
    if MODEL_FAMILY == "dual":
        payload["config"]["dual"] = {
            "mid_dim": DUAL_MID_DIM,
            "stage0_num_segments": DUAL_STAGE0_NUM_SEGMENTS,
            "stage1_num_segments": DUAL_STAGE1_NUM_SEGMENTS,
            "stage0_seg_width": _optional_seg_width(DUAL_STAGE0_SEG_WIDTH),
            "stage1_seg_width": _optional_seg_width(DUAL_STAGE1_SEG_WIDTH),
        }
    if LOAD_PATH is not None:
        payload["config"]["load_path"] = str(LOAD_PATH)
    if SAVE_PATH is not None:
        payload["config"]["save_path"] = str(SAVE_PATH)
    summary_path = write_summary(SUMMARY_PATH, payload)
    if SAVE_PATH is not None:
        SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": payload["config"],
                "metrics": payload["metrics"],
            },
            SAVE_PATH,
        )
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage grid L2RE = {adam_stage_metrics['grid_l2re']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue grid L2RE = {adam_continue_metrics['grid_l2re']:.3e}")
    print(f"[{CASE_NAME}] grid L2RE = {final_metrics['grid_l2re']:.3e}")
    print(f"[{CASE_NAME}] u0 RMSE = {final_metrics['u0_rmse']:.3e}")
    print(f"[{CASE_NAME}] ut0 RMSE = {final_metrics['ut0_rmse']:.3e}")
    if SAVE_PATH is not None:
        print(f"[{CASE_NAME}] checkpoint = {SAVE_PATH}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["k", "tab:blue", "tab:orange", "tab:green", "tab:red"]
        for color, t_snap in zip(colors, [0.0, 0.25, 0.50, 0.75, 1.0]):
            xt_line = torch.stack([x, torch.full_like(x, float(t_snap))], dim=1)
            pred = model_forward(xt_line).detach().cpu().numpy().reshape(-1)
            true = exact_solution(xt_line).detach().cpu().numpy().reshape(-1)
            ax.plot(x.detach().cpu().numpy(), true, color=color, linewidth=2, alpha=0.75, label=f"ref t={t_snap:.2f}")
            ax.plot(x.detach().cpu().numpy(), pred, color=color, linestyle="--", linewidth=1.5, label=f"model t={t_snap:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x,t)")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        out1 = EXAMPLE_DIR / "wave1d_c_snapshots.png"
        fig.tight_layout()
        fig.savefig(out1, dpi=150)
        print(f"[{CASE_NAME}] saved {out1}")

        fig2, ax2 = plt.subplots(figsize=(7, 3))
        u_pred = model_forward(xt)
        u_true = exact_solution(xt)
        err_img = (u_pred - u_true).abs().view(GRID_NX, GRID_NT).detach().cpu().numpy()
        im = ax2.imshow(err_img.T, origin="lower", aspect="auto", extent=[0, 1, 0, 1])
        ax2.set_xlabel("x")
        ax2.set_ylabel("t")
        ax2.set_title("|u - u*|")
        fig2.colorbar(im, ax=ax2, shrink=0.85)
        out2 = EXAMPLE_DIR / "wave1d_c_error.png"
        fig2.tight_layout()
        fig2.savefig(out2, dpi=150)
        print(f"[{CASE_NAME}] saved {out2}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
