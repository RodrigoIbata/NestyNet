# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
from torch.func import functional_call

import nestynet
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.default_setup import dtype, initialize_environment, np_dtype
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None else int(default)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else float(default)


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


EXAMPLE_DIR = Path(__file__).resolve().parent
ROOT = EXAMPLE_DIR.parents[1]

CASE_NAME = "Wave1d-C-hard-hybrid"
DEFAULT_FILEPATH = str(ROOT / "data" / "wave1d_c_supervised.csv")
SUMMARY_PATH = EXAMPLE_DIR / "fit_wave1d_c_hard_hybrid_summary.json"

SEED = env_int("WAVE1D_HARD_HYBRID_SEED", 42)
prng_global = initialize_environment(seed=SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(dtype)

MODEL_BASE_NAME = os.environ.get("WAVE1D_HARD_HYBRID_MODEL_BASE_NAME", "G_Model").strip()
if MODEL_BASE_NAME != "G_Model":
    raise ValueError(
        "fit_wave1d_c_hard_hybrid.py currently supports "
        "WAVE1D_HARD_HYBRID_MODEL_BASE_NAME='G_Model' only."
    )

MODEL_FAMILY = os.environ.get("WAVE1D_HARD_HYBRID_MODEL_FAMILY", "dual").strip().lower()
if MODEL_FAMILY not in {"single", "dual"}:
    raise ValueError(
        "Unsupported WAVE1D_HARD_HYBRID_MODEL_FAMILY="
        f"{MODEL_FAMILY!r}; expected 'single' or 'dual'."
    )

MODEL_SCALE = env_float("WAVE1D_HARD_HYBRID_MODEL_SCALE", 0.1)
NUM_SEGMENTS = env_int("WAVE1D_HARD_HYBRID_NUM_SEGMENTS", 32 if MODEL_FAMILY == "dual" else 64)
SEG_WIDTH = env_int("WAVE1D_HARD_HYBRID_SEG_WIDTH", 4)
DUAL_MID_DIM = env_int("WAVE1D_HARD_HYBRID_DUAL_MID_DIM", 4)
DUAL_STAGE0_SEG_WIDTH = env_int("WAVE1D_HARD_HYBRID_STAGE0_SEG_WIDTH", 2)
DUAL_STAGE1_SEG_WIDTH = env_int("WAVE1D_HARD_HYBRID_STAGE1_SEG_WIDTH", 0)

ADAM_EPOCHS = env_int("WAVE1D_HARD_HYBRID_ADAM_EPOCHS", 2000)
ADAM_LR = env_float("WAVE1D_HARD_HYBRID_ADAM_LR", 1.0e-3)
ADAM_WEIGHT_DECAY = env_float("WAVE1D_HARD_HYBRID_ADAM_WEIGHT_DECAY", 0.0)
PRINT_EVERY = env_int("WAVE1D_HARD_HYBRID_PRINT_EVERY", 50)
OPT_SCHEDULE = os.environ.get("WAVE1D_HARD_HYBRID_OPT_SCHEDULE", "adam").strip().lower()
if OPT_SCHEDULE not in {"adam", "lm", "adam_lm"}:
    raise ValueError(
        "Unsupported WAVE1D_HARD_HYBRID_OPT_SCHEDULE="
        f"{OPT_SCHEDULE!r}; expected 'adam', 'lm', or 'adam_lm'."
    )
LM_EPOCHS = env_int("WAVE1D_HARD_HYBRID_LM_EPOCHS", 50)
LM_PRINT_EVERY = env_int("WAVE1D_HARD_HYBRID_LM_PRINT_EVERY", 10)

BATCH_SIZE = env_int("WAVE1D_HARD_HYBRID_BATCH", 4096)
NDATA_SELECT = env_int("WAVE1D_HARD_HYBRID_NDATA_SELECT", BATCH_SIZE)
NDATA_SELECT_VAL = env_int("WAVE1D_HARD_HYBRID_NDATA_SELECT_VAL", BATCH_SIZE)
SHUFFLE_TRAIN = env_flag("WAVE1D_HARD_HYBRID_SHUFFLE_TRAIN", False)

N_COLLOCATION = env_int("WAVE1D_HARD_HYBRID_COLL", 8192)
STATIC_POINTS = env_flag("WAVE1D_HARD_HYBRID_STATIC_POINTS", True)
DATA_WEIGHT = env_float("WAVE1D_HARD_HYBRID_DATA_WEIGHT", 1.0)
PDE_WEIGHT = env_float("WAVE1D_HARD_HYBRID_PDE_WEIGHT", 1.0)
LM_STRATEGY = os.environ.get(
    "WAVE1D_HARD_HYBRID_LM_STRATEGY",
    "matfree" if PDE_WEIGHT != 0.0 else "direct_solve",
).strip().lower()
if LM_STRATEGY not in {"direct_solve", "explicit", "matfree"}:
    raise ValueError(
        "Unsupported WAVE1D_HARD_HYBRID_LM_STRATEGY="
        f"{LM_STRATEGY!r}; expected 'direct_solve', 'explicit', or 'matfree'."
    )

HARD_ENVELOPE = os.environ.get("WAVE1D_HARD_HYBRID_HARD_ENVELOPE", "poly").strip().lower()
if HARD_ENVELOPE not in {"poly", "sinpi"}:
    raise ValueError(
        "Unsupported WAVE1D_HARD_HYBRID_HARD_ENVELOPE="
        f"{HARD_ENVELOPE!r}; expected 'poly' or 'sinpi'."
    )

GRID_NX = env_int("WAVE1D_HARD_HYBRID_GRID_NX", 257)
GRID_NT = env_int("WAVE1D_HARD_HYBRID_GRID_NT", 257)
EVAL_BATCH_SIZE = env_int("WAVE1D_HARD_HYBRID_EVAL_BATCH", 8192)

WAVE_SPEED = 2.0
MODE_A = 4
RAW_INPUT_DIM = 2

_STATIC_COLL_POINTS: torch.Tensor | None = None


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    return (
        torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        + 0.5 * torch.sin(float(MODE_A) * math.pi * x) * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )


def exact_grad(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    ux = (
        math.pi * torch.cos(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        + 0.5
        * float(MODE_A)
        * math.pi
        * torch.cos(float(MODE_A) * math.pi * x)
        * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    ut = (
        -math.pi * WAVE_SPEED * torch.sin(math.pi * x) * torch.sin(math.pi * WAVE_SPEED * t)
        - 0.5
        * float(MODE_A)
        * math.pi
        * WAVE_SPEED
        * torch.sin(float(MODE_A) * math.pi * x)
        * torch.sin(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    return torch.cat([ux, ut], dim=1)


def exact_hessian_diag(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    u_xx = (
        -(math.pi ** 2) * torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        - 0.5
        * (float(MODE_A) * math.pi) ** 2
        * torch.sin(float(MODE_A) * math.pi * x)
        * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    u_tt = (
        -(math.pi * WAVE_SPEED) ** 2 * torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        - 0.5
        * (float(MODE_A) * math.pi * WAVE_SPEED) ** 2
        * torch.sin(float(MODE_A) * math.pi * x)
        * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    h = torch.zeros(xt.shape[0], 1, 2, 2, device=xt.device, dtype=xt.dtype)
    h[:, 0, 0, 0] = u_xx[:, 0]
    h[:, 0, 1, 1] = u_tt[:, 0]
    return h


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


def mean_square_residual(value: torch.Tensor) -> torch.Tensor:
    return value.square().mean()


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = float(target.square().sum().sqrt().item())
    if denom <= 0.0:
        return 0.0
    return float((pred - target).square().sum().sqrt().item() / denom)


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).square().mean().sqrt().item())


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters()))


def _optional_seg_width(value: int) -> int | None:
    return None if int(value) <= 0 else int(value)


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


def wave_sampler(n, Nx, dev, dt):
    return torch.rand(int(n), int(Nx), device=dev, dtype=dt)


def _is_dual_segmented_kernel(kernel: object) -> bool:
    return hasattr(kernel, "stage0") and hasattr(kernel, "stage1")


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
    dtype_local: torch.dtype,
    device_local: torch.device,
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
    return [tensor.to(device=device_local, dtype=dtype_local) for tensor in tangents]


def _stage_full_ostp_from_active_grads(
    base_model,
    active_grads: list[torch.Tensor],
    *,
    dtype_local: torch.dtype,
    device_local: torch.device,
) -> torch.Tensor:
    full_size = _stage_full_tsop_size(base_model)
    if full_size == 0:
        return torch.zeros(0, device=device_local, dtype=dtype_local)

    full_tsop = torch.zeros(full_size, device=device_local, dtype=dtype_local)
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
    dtype_local: torch.dtype,
    device_local: torch.device,
) -> tuple[list[str], list[torch.Tensor], tuple[torch.Tensor, ...]]:
    ctx = _dual_named_parameter_context(dual_kernel)
    v = v.reshape(-1).to(dtype=dtype_local, device=device_local)

    full_p0 = int(getattr(dual_kernel, "P0", sum(param.numel() for param in ctx["ps0"])))
    full_p1 = int(getattr(dual_kernel, "P1", sum(param.numel() for param in ctx["ps1"])))
    if v.numel() != full_p0 + full_p1:
        raise RuntimeError(
            f"Wave1d dual grad JVP expected tangent size {full_p0 + full_p1}, got {v.numel()}."
        )

    stage0_tangents = _stage_active_tangent_sequence(
        ctx["stage0"],
        v[:full_p0],
        dtype_local=dtype_local,
        device_local=device_local,
    )
    stage1_tangents = _stage_active_tangent_sequence(
        ctx["stage1"],
        v[full_p0:],
        dtype_local=dtype_local,
        device_local=device_local,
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
        dtype_local=dtype_local,
        device_local=device_local,
    )
    g1_ostp = _stage_full_ostp_from_active_grads(
        ctx["stage1"],
        g1_active,
        dtype_local=dtype_local,
        device_local=device_local,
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
        dtype_local=x.dtype,
        device_local=x.device,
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


class HardConstraintObservationTransform(nestynet.adaptors.ObservationTransform):
    n_outputs = 1

    @staticmethod
    def predict_raw(x: torch.Tensor, f_raw: torch.Tensor) -> torch.Tensor:
        return initial_displacement(x) + hard_constraint_terms(x)["env"] * f_raw

    def build_cache(self, x, y, f):
        env = hard_constraint_terms(x)["env"]
        base = initial_displacement(x)
        pred = base + env * f
        return {"x": x, "y": y, "f": f, "env": env, "base": base, "pred": pred}

    def residuals(self, x, y, f):
        return y - self.predict_raw(x, f)

    def jvp(self, cache, df, out_dim=None):
        env = cache["env"]
        if out_dim is None:
            if df.ndim == 1:
                return -(env[:, 0] * df)
            if df.ndim == 2:
                return -(env * df)
            if df.ndim == 3:
                return -(env.unsqueeze(1) * df)
            raise ValueError(f"HardConstraintObservationTransform.jvp expected df ndim 1/2/3, got {df.ndim}")

        if df.ndim == 1:
            return -(env[:, 0] * df)
        if df.ndim == 2:
            if df.shape[1] == 1:
                return -(env[:, 0] * df[:, 0])
            return -(env[:, 0:1] * df)
        if df.ndim == 3:
            return -(env[:, 0:1] * df[..., 0])
        raise ValueError(f"HardConstraintObservationTransform.jvp expected df ndim 1/2/3, got {df.ndim}")

    def vjp(self, cache, w, out_dim=None):
        env = cache["env"]
        if w.ndim == 1:
            w = w.unsqueeze(-1)
        return -(env * w)


class HardConstraintDataAdaptor(nestynet.adaptors.ObservationTransformAdaptor):
    def __init__(self, provider: torch.nn.Module):
        super().__init__(provider, HardConstraintObservationTransform(), preserve_owner=True)
        self.skip_jac_sanity = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.transform.predict_raw(x, self.provider(x))

    def residuals_lm(self, _p, model_fn, data, *, track_grad: bool = False):
        x, y = data[0], data[1]
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()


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

        rows = (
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

        env_terms = hard_constraint_terms(x)
        env = env_terms["env"]
        alpha = env_terms["env_tt"] - (self.c ** 2) * env_terms["env_xx"]
        beta_x = -2.0 * (self.c ** 2) * env_terms["env_x"]
        beta_t = 2.0 * env_terms["env_t"]
        const = -(self.c ** 2) * initial_displacement_xx(x)

        mc["hard_env"] = env
        mc["hard_alpha"] = alpha
        mc["hard_beta_x"] = beta_x
        mc["hard_beta_t"] = beta_t
        mc["hard_const"] = const

        return (
            const
            + alpha * raw_v
            + beta_x * raw_grad[:, :, 0]
            + beta_t * raw_grad[:, :, self.time_axis]
            + env * raw_pde
        )

    def vjp(self, cache, w, out_dim=None, **kw):
        flat = w.reshape(-1)
        n_pde = int(cache.get("n_pde", 0))
        if flat.numel() != n_pde:
            raise RuntimeError(
                f"Wave1d hard-constraint vjp expected {n_pde} PDE weights, got {flat.numel()}."
            )
        mc = cache["model_cache_pde"]
        w_pde = flat.view(mc["x"].size(0), cache["O"])
        g = self.Kern._get("analytic_vjp_from_cache")(mc, mc["hard_alpha"] * w_pde, out_dim=out_dim)
        W = torch.zeros(
            w_pde.size(0),
            w_pde.size(1),
            self.input_dim,
            device=w_pde.device,
            dtype=w_pde.dtype,
        )
        W[..., 0] = mc["hard_beta_x"] * w_pde
        W[..., self.time_axis] = mc["hard_beta_t"] * w_pde
        g = g + self._grad_vjp(mc, W, out_dim=out_dim)
        g = g + self._pde_vjp(mc, mc["hard_env"] * w_pde, out_dim=out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        mc = cache["model_cache_pde"]
        j_val = self._collapse_value_shape(self.Kern._get("analytic_jvp_from_cache")(mc, v, out_dim))
        j_grad = self._collapse_grad_shape(self._grad_jvp(mc, v, out_dim))
        j_pde = self._collapse_value_shape(self._pde_jvp(mc, v, out_dim))
        return (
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


def build_kernel(nxvars: int, nyvars: int) -> torch.nn.Module:
    if nxvars != RAW_INPUT_DIM or nyvars != 1:
        raise ValueError(f"Expected nxvars=2 and nyvars=1, got nxvars={nxvars}, nyvars={nyvars}.")

    if MODEL_FAMILY == "single":
        base_model = nestynet.nets.NestyNet_Model(
            MODEL_BASE_NAME,
            nyvars,
            nxvars,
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

    stage0_model = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        DUAL_MID_DIM,
        nxvars,
        NUM_SEGMENTS,
        MODEL_SCALE,
        dtype,
        device,
        seg_width=_optional_seg_width(DUAL_STAGE0_SEG_WIDTH),
    ).to(device).to(dtype)
    stage1_model = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        nyvars,
        DUAL_MID_DIM,
        NUM_SEGMENTS,
        MODEL_SCALE,
        dtype,
        device,
        seg_width=_optional_seg_width(DUAL_STAGE1_SEG_WIDTH),
    ).to(device).to(dtype)
    stage0_adapt = nestynet.adaptors.SegmentedAdaptor(
        stage0_model,
        segments=torch.arange(NUM_SEGMENTS, device=device),
    )
    stage1_adapt = nestynet.adaptors.SegmentedAdaptor(
        stage1_model,
        segments=torch.arange(NUM_SEGMENTS, device=device),
    )
    return nestynet.adaptors.DualSegmentedAdaptor(stage0_adapt, stage1_adapt).to(device).to(dtype)


def model_forward(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    raw = model.forward(x)
    return initial_displacement(x) + hard_constraint_terms(x)["env"] * raw


def model_forward_with_derivatives(
    model: torch.nn.Module,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_req = x.detach().clone().requires_grad_(True)
    u = model_forward(model, x_req)
    grad = torch.autograd.grad(u.sum(), x_req, create_graph=True)[0]
    u_x = grad[:, 0:1]
    u_t = grad[:, 1:2]
    u_xx = torch.autograd.grad(u_x.sum(), x_req, create_graph=False, retain_graph=True)[0][:, 0:1]
    u_tt = torch.autograd.grad(u_t.sum(), x_req, create_graph=False)[0][:, 1:2]
    return u.detach(), grad.detach(), u_xx.detach(), u_tt.detach()


def pde_residual(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    x_req = x.detach().clone().requires_grad_(True)
    u = model_forward(model, x_req)
    grad = torch.autograd.grad(u.sum(), x_req, create_graph=True)[0]
    u_x = grad[:, 0:1]
    u_t = grad[:, 1:2]
    u_xx = torch.autograd.grad(u_x.sum(), x_req, create_graph=True, retain_graph=True)[0][:, 0:1]
    u_tt = torch.autograd.grad(u_t.sum(), x_req, create_graph=True)[0][:, 1:2]
    return u_tt - (WAVE_SPEED ** 2) * u_xx


def build_grid() -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, GRID_NX, device=device, dtype=dtype)
    t = torch.linspace(0.0, 1.0, GRID_NT, device=device, dtype=dtype)
    x_mesh, t_mesh = torch.meshgrid(x, t, indexing="ij")
    return torch.stack([x_mesh.reshape(-1), t_mesh.reshape(-1)], dim=1)


def _batched_cat(x: torch.Tensor, fn):
    parts = []
    for start in range(0, x.shape[0], EVAL_BATCH_SIZE):
        stop = min(start + EVAL_BATCH_SIZE, x.shape[0])
        parts.append(fn(x[start:stop]))
    return torch.cat(parts, dim=0)


def evaluate_derivative_metrics(model: torch.nn.Module, grid: torch.Tensor) -> dict[str, float]:
    pred = []
    grad = []
    u_xx = []
    u_tt = []
    for start in range(0, grid.shape[0], EVAL_BATCH_SIZE):
        stop = min(start + EVAL_BATCH_SIZE, grid.shape[0])
        u_b, g_b, u_xx_b, u_tt_b = model_forward_with_derivatives(model, grid[start:stop])
        pred.append(u_b)
        grad.append(g_b)
        u_xx.append(u_xx_b)
        u_tt.append(u_tt_b)
    pred_all = torch.cat(pred, dim=0)
    grad_all = torch.cat(grad, dim=0)
    u_xx_all = torch.cat(u_xx, dim=0)
    u_tt_all = torch.cat(u_tt, dim=0)

    target = exact_solution(grid)
    grad_target = exact_grad(grid)
    hess_target = exact_hessian_diag(grid)
    pde_val = u_tt_all - (WAVE_SPEED ** 2) * u_xx_all

    return {
        "grid_rel_l2": relative_l2(pred_all, target),
        "grid_rmse": rmse(pred_all, target),
        "grid_max_abs": float(torch.max(torch.abs(pred_all - target)).item()),
        "grid_du_dx_rmse": rmse(grad_all[:, 0:1], grad_target[:, 0:1]),
        "grid_du_dt_rmse": rmse(grad_all[:, 1:2], grad_target[:, 1:2]),
        "grid_du_dxx_rmse": rmse(u_xx_all, hess_target[:, 0, 0, 0:1]),
        "grid_du_dtt_rmse": rmse(u_tt_all, hess_target[:, 0, 1, 1:2]),
        "pde_rmse": rmse(pde_val, torch.zeros_like(pde_val)),
        "pde_max_abs": float(torch.max(torch.abs(pde_val)).item()),
    }


def evaluate_constraint_metrics(model: torch.nn.Module) -> dict[str, float]:
    t = torch.linspace(0.0, 1.0, GRID_NT, device=device, dtype=dtype)
    x = torch.linspace(0.0, 1.0, GRID_NX, device=device, dtype=dtype)

    left = torch.stack([torch.zeros_like(t), t], dim=1)
    right = torch.stack([torch.ones_like(t), t], dim=1)
    bc = torch.cat([left, right], dim=0)

    ic = torch.stack([x, torch.zeros_like(x)], dim=1)
    iv = ic.detach().clone().requires_grad_(True)

    with torch.no_grad():
        bc_pred = model_forward(model, bc)
        ic_pred = model_forward(model, ic)
        bc_err = rmse(bc_pred, exact_solution(bc))
        ic_err = rmse(ic_pred, initial_displacement(ic))

    u_iv = model_forward(model, iv)
    grad_iv = torch.autograd.grad(u_iv.sum(), iv, create_graph=False)[0][:, 1:2]
    iv_err = rmse(grad_iv.detach(), initial_velocity(iv))
    return {
        "bc_rmse": bc_err,
        "ic_rmse": ic_err,
        "iv_rmse": iv_err,
    }


def sample_collocation_points() -> torch.Tensor:
    global _STATIC_COLL_POINTS
    if STATIC_POINTS and _STATIC_COLL_POINTS is not None:
        return _STATIC_COLL_POINTS.clone()
    coll = torch.rand(N_COLLOCATION, RAW_INPUT_DIM, device=device, dtype=dtype)
    if STATIC_POINTS:
        _STATIC_COLL_POINTS = coll
    return coll.clone()


def mean_loader_mse(model: torch.nn.Module, loader) -> float:
    total_sq = 0.0
    total_n = 0
    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device=device, dtype=dtype)
            y_batch = y_batch.to(device=device, dtype=dtype)
            pred = model_forward(model, x_batch)
            err = pred - y_batch
            total_sq += float(err.square().sum().item())
            total_n += int(err.numel())
    return total_sq / max(total_n, 1)


def build_lm_optimizer(
    model: torch.nn.Module,
    train_loader,
    val_loader,
) -> Predictive_LM_Optimizer:
    data_provider = HardConstraintDataAdaptor(model).to(device)
    pde_provider = Wave1DHardConstraintProvider(
        model,
        c=WAVE_SPEED,
        n_collocation=N_COLLOCATION,
        input_dim=RAW_INPUT_DIM,
        sampler=wave_sampler,
        dtype=dtype,
        static_points=STATIC_POINTS,
    ).to(device)

    def data_factory(loader, *, weight: float):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[data_provider],
                dataloader=loader,
                device=device,
                weight=float(weight),
            )

        return factory

    def pde_factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[pde_provider],
            dataloader=None,
            device=device,
            weight=float(PDE_WEIGHT),
        )

    residual_module_factories = [data_factory(train_loader, weight=DATA_WEIGHT)]
    if PDE_WEIGHT != 0.0:
        residual_module_factories.append(pde_factory)

    residual_module_factories_val = [data_factory(val_loader, weight=1.0)]

    cfg = LMConfig(
        verbose=False,
        iter_info=LM_PRINT_EVERY,
        LM_strategy=LM_STRATEGY,
        max_iter=LM_EPOCHS,
        chisq_tol=1.0e-12,
    )
    return Predictive_LM_Optimizer(
        list(model.parameters()),
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg,
    )


def setup(filepath: str | None = None):
    if filepath is None:
        filepath = DEFAULT_FILEPATH

    x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    nyvars = y_data.shape[1]

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=NDATA_SELECT,
        ndata_select_val=NDATA_SELECT_VAL,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=NDATA_SELECT,
        ndata_select_val=NDATA_SELECT_VAL,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )

    train_loader = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=BATCH_SIZE,
        shuffle=SHUFFLE_TRAIN,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    model = build_kernel(nxvars, nyvars)
    adam_optimizer = torch.optim.Adam(
        model.parameters(),
        lr=ADAM_LR,
        weight_decay=ADAM_WEIGHT_DECAY,
    )
    return model, adam_optimizer, train_loader, val_loader, filepath


def main() -> int:
    t0 = time.perf_counter()
    model, adam_optimizer, train_loader, val_loader, filepath = setup()

    print(f"Device: {device}, data type: {dtype}")
    print(f"Dataset: {filepath}")
    print(f"Model family: {MODEL_FAMILY}")
    print(f"Parameters: {count_parameters(model)}")
    print(
        f"Config: schedule={OPT_SCHEDULE} data_weight={DATA_WEIGHT:.3e} "
        f"pde_weight={PDE_WEIGHT:.3e} n_collocation={N_COLLOCATION} static_points={STATIC_POINTS}"
    )

    initial_val_mse = mean_loader_mse(model, val_loader)
    best_val_mse = float("inf")
    best_epoch = -1
    best_phase = "init"
    best_state = copy.deepcopy(model.state_dict())
    train_objective_history: list[float] = []
    train_data_history: list[float] = []
    train_pde_history: list[float] = []
    lm_objective_history: list[float] = []
    lm_val_history: list[float | None] = []

    if initial_val_mse < best_val_mse:
        best_val_mse = initial_val_mse
        best_epoch = -1
        best_state = copy.deepcopy(model.state_dict())

    if OPT_SCHEDULE in {"adam", "adam_lm"}:
        for epoch in range(ADAM_EPOCHS + 1):
            model.train()
            epoch_total = 0.0
            epoch_data = 0.0
            epoch_pde = 0.0
            nbatches = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(device=device, dtype=dtype)
                y_batch = y_batch.to(device=device, dtype=dtype)
                x_coll = sample_collocation_points()

                adam_optimizer.zero_grad(set_to_none=True)
                pred = model_forward(model, x_batch)
                data_loss = mean_square_residual(pred - y_batch)
                pde_loss = mean_square_residual(pde_residual(model, x_coll))
                total_loss = DATA_WEIGHT * data_loss + PDE_WEIGHT * pde_loss
                total_loss.backward()
                adam_optimizer.step()

                epoch_total += float(total_loss.detach().item())
                epoch_data += float(data_loss.detach().item())
                epoch_pde += float(pde_loss.detach().item())
                nbatches += 1

            avg_total = epoch_total / max(nbatches, 1)
            avg_data = epoch_data / max(nbatches, 1)
            avg_pde = epoch_pde / max(nbatches, 1)
            train_objective_history.append(avg_total)
            train_data_history.append(avg_data)
            train_pde_history.append(avg_pde)

            train_mse = mean_loader_mse(model, train_loader)
            val_mse = mean_loader_mse(model, val_loader)
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                best_phase = "adam"
                best_state = copy.deepcopy(model.state_dict())

            if epoch % max(1, PRINT_EVERY) == 0:
                print(
                    f"[{CASE_NAME} Adam] epoch={epoch:4d} "
                    f"obj={avg_total:.6e} data={avg_data:.6e} pde={avg_pde:.6e} "
                    f"train_mse={train_mse:.6e} val_mse={val_mse:.6e}"
                )

    if OPT_SCHEDULE in {"lm", "adam_lm"} and LM_EPOCHS > 0:
        if OPT_SCHEDULE == "adam_lm":
            model.load_state_dict(best_state)
        lm_optimizer = build_lm_optimizer(model, train_loader, val_loader)
        for epoch in range(LM_EPOCHS):
            loss, loss_val = lm_optimizer.step()
            loss_f = float(loss)
            loss_val_f = None if loss_val is None else float(loss_val)
            lm_objective_history.append(loss_f)
            lm_val_history.append(loss_val_f)

            train_mse = mean_loader_mse(model, train_loader)
            val_mse = mean_loader_mse(model, val_loader)
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                best_epoch = epoch
                best_phase = "lm"
                best_state = copy.deepcopy(model.state_dict())

            if epoch % max(1, LM_PRINT_EVERY) == 0:
                print(
                    f"[{CASE_NAME} LM] epoch={epoch:4d} "
                    f"chi2={loss_f:.6e} val_obj="
                    f"{'n/a' if loss_val_f is None else f'{loss_val_f:.6e}'} "
                    f"train_mse={train_mse:.6e} val_mse={val_mse:.6e}"
                )
            if lm_optimizer.state["halt"]:
                print(f"[{CASE_NAME} LM] halted at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()

    grid = build_grid()
    derivative_metrics = evaluate_derivative_metrics(model, grid)
    constraint_metrics = evaluate_constraint_metrics(model)
    final_train_mse = mean_loader_mse(model, train_loader)
    final_val_mse = mean_loader_mse(model, val_loader)
    wall_s = time.perf_counter() - t0

    summary = {
        "case_name": CASE_NAME,
        "dataset": filepath,
        "device": str(device),
        "parameter_count": count_parameters(model),
        "config": {
            "seed": SEED,
            "model_base_name": MODEL_BASE_NAME,
            "model_family": MODEL_FAMILY,
            "model_scale": MODEL_SCALE,
            "num_segments": NUM_SEGMENTS,
            "seg_width": _optional_seg_width(SEG_WIDTH),
            "dual_mid_dim": DUAL_MID_DIM,
            "dual_stage0_seg_width": _optional_seg_width(DUAL_STAGE0_SEG_WIDTH),
            "dual_stage1_seg_width": _optional_seg_width(DUAL_STAGE1_SEG_WIDTH),
            "hard_envelope": HARD_ENVELOPE,
            "opt_schedule": OPT_SCHEDULE,
            "adam_epochs": ADAM_EPOCHS,
            "adam_lr": ADAM_LR,
            "adam_weight_decay": ADAM_WEIGHT_DECAY,
            "lm_epochs": LM_EPOCHS,
            "lm_strategy": LM_STRATEGY,
            "lm_print_every": LM_PRINT_EVERY,
            "batch_size": BATCH_SIZE,
            "ndata_select": NDATA_SELECT,
            "ndata_select_val": NDATA_SELECT_VAL,
            "shuffle_train": SHUFFLE_TRAIN,
            "n_collocation": N_COLLOCATION,
            "static_points": STATIC_POINTS,
            "data_weight": DATA_WEIGHT,
            "pde_weight": PDE_WEIGHT,
            "grid_nx": GRID_NX,
            "grid_nt": GRID_NT,
            "eval_batch_size": EVAL_BATCH_SIZE,
        },
        "metrics": {
            "final_train_mse": final_train_mse,
            "final_val_mse": final_val_mse,
            "best_val_mse": best_val_mse,
            "best_val_epoch": best_epoch,
            "best_phase": best_phase,
            **derivative_metrics,
            **constraint_metrics,
            "wall_s": wall_s,
        },
        "training": {
            "initial_val_mse": initial_val_mse,
            "objective_history": train_objective_history,
            "data_history": train_data_history,
            "pde_history": train_pde_history,
            "lm_objective_history": lm_objective_history,
            "lm_val_history": lm_val_history,
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f"[{CASE_NAME}] final train MSE = {final_train_mse:.6e}")
    print(f"[{CASE_NAME}] final val   MSE = {final_val_mse:.6e}")
    print(f"[{CASE_NAME}] best  val   MSE = {best_val_mse:.6e} at epoch {best_epoch}")
    print(f"[{CASE_NAME}] grid rel L2   = {derivative_metrics['grid_rel_l2']:.6e}")
    print(f"[{CASE_NAME}] PDE  RMSE     = {derivative_metrics['pde_rmse']:.6e}")
    print(f"[{CASE_NAME}] BC/IC/IV RMSE = {constraint_metrics['bc_rmse']:.3e} / {constraint_metrics['ic_rmse']:.3e} / {constraint_metrics['iv_rmse']:.3e}")
    print(f"[{CASE_NAME}] summary       = {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
