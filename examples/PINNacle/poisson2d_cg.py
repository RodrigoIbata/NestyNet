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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from common import (
    configure_runtime_caches,
    count_parameters,
    env_bool,
    env_float,
    env_int,
    select_device,
    write_summary,
)
from geometry import (
    l_shape_boundary_points,
    l_shape_mask,
    sample_l_shape,
)
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Poisson2d-CG"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_POISSON2D_CG_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_POISSON2D_CG_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


OUTER_BOUNDS = (0.0, 1.0, 0.0, 1.0)
CUTOUT_BOUNDS = (0.5, 1.0, 0.5, 1.0)
MODE1_X = env_int("PINNACLE_POISSON2D_CG_MODE1_X", 2)
MODE1_Y = env_int("PINNACLE_POISSON2D_CG_MODE1_Y", 2)
MODE2_X = env_int("PINNACLE_POISSON2D_CG_MODE2_X", 6)
MODE2_Y = env_int("PINNACLE_POISSON2D_CG_MODE2_Y", 4)
MODE2_AMP = env_float("PINNACLE_POISSON2D_CG_MODE2_AMP", 0.35)
NUM_SEGMENTS = env_int("PINNACLE_POISSON2D_CG_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_POISSON2D_CG_MODEL_SCALE", 0.1)
N_COLLOCATION = env_int("PINNACLE_POISSON2D_CG_COLL", 4096)
N_BC = env_int("PINNACLE_POISSON2D_CG_N_BC", 768)
PDE_WEIGHT = env_float("PINNACLE_POISSON2D_CG_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_POISSON2D_CG_BC_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_POISSON2D_CG_EPOCHS", 400)
PRINT_EVERY = env_int("PINNACLE_POISSON2D_CG_PRINT_EVERY", 25)
N_PER_SEGMENT = env_int("PINNACLE_POISSON2D_CG_N_PER_SEGMENT", 128)
N_VAL = env_int("PINNACLE_POISSON2D_CG_N_VAL", 4096)
GRID_N = env_int("PINNACLE_POISSON2D_CG_GRID_N", 192)
SUMMARY_PATH = EXAMPLE_DIR / "poisson2d_cg_summary.json"


def mode_field(xy: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(float(mode_x) * math.pi * x) * torch.sin(float(mode_y) * math.pi * y)


def eigenvalue(mode_x: int, mode_y: int) -> float:
    return float((mode_x * mode_x + mode_y * mode_y) * (math.pi ** 2))


LAMBDA1 = eigenvalue(MODE1_X, MODE1_Y)
LAMBDA2 = eigenvalue(MODE2_X, MODE2_Y)


def exact_solution(xy: torch.Tensor) -> torch.Tensor:
    return mode_field(xy, MODE1_X, MODE1_Y) + MODE2_AMP * mode_field(xy, MODE2_X, MODE2_Y)


def source_term(xy: torch.Tensor) -> torch.Tensor:
    return -LAMBDA1 * mode_field(xy, MODE1_X, MODE1_Y) - MODE2_AMP * LAMBDA2 * mode_field(xy, MODE2_X, MODE2_Y)


def poisson_sampler(n, Nx, dev, dt):
    return sample_l_shape(
        int(n),
        outer_bounds=OUTER_BOUNDS,
        cutout_bounds=CUTOUT_BOUNDS,
        device=dev,
        dtype=dt,
    )


BC_POINTS = l_shape_boundary_points(
    outer_bounds=OUTER_BOUNDS,
    cutout_bounds=CUTOUT_BOUNDS,
    n_per_segment=N_PER_SEGMENT,
    device=torch.device("cpu"),
    dtype=torch.float64,
)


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


class Poisson2DComplexGeometry(nestynet.adaptors.PDESegmentedAdaptor):
    def __init__(self, kernel, **kw):
        super().__init__(kernel, **kw)
        self.skip_jac_sanity = True

    def pde_residual(self, x, mc):
        try:
            lap = self.Kern._get("grad_grad_trace_from_cache")(mc)
        except Exception:
            H = self.base_model.grad_grad(x)
            lap = H.diagonal(0, -2, -1).sum(-1)
        return lap - source_term(x)

    def bc_target(self, x_bc):
        return exact_solution(x_bc)


def poisson_factory(_optim):
    provider = Poisson2DComplexGeometry(
        seg_adapt,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        bc_points=BC_POINTS,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        sampler=poisson_sampler,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def grid_eval_points(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(OUTER_BOUNDS[0], OUTER_BOUNDS[1], int(n), device=device, dtype=dtype)
    y = torch.linspace(OUTER_BOUNDS[2], OUTER_BOUNDS[3], int(n), device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    mask = l_shape_mask(xy, outer_bounds=OUTER_BOUNDS, cutout_bounds=CUTOUT_BOUNDS)
    return xy, mask


def main() -> int:
    cfg = LMConfig(
        verbose=False,
        iter_info=PRINT_EVERY,
        LM_strategy="direct_solve",
        max_iter=MAX_EPOCHS,
        chisq_tol=1e-12,
    )
    params = list(model.parameters())
    t0 = time.perf_counter()
    optim = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)
    final_loss = None
    for epoch in range(MAX_EPOCHS):
        final_loss, _ = optim.step()
        if epoch % PRINT_EVERY == 0:
            print(f"[{CASE_NAME}] {epoch:5d}  chi2 = {final_loss:.3e}")
        if optim.state["halt"]:
            break
    wall_s = time.perf_counter() - t0

    with torch.no_grad():
        x_val = sample_l_shape(
            N_VAL,
            outer_bounds=OUTER_BOUNDS,
            cutout_bounds=CUTOUT_BOUNDS,
            device=device,
            dtype=dtype,
        )
        u_pred = seg_adapt.forward(x_val)
        u_true = exact_solution(x_val)
        val_l2re = relative_l2_error(u_pred, u_true)
        val_rmse = rmse(u_pred, u_true)

        mc_val = seg_adapt.build_cache((x_val, torch.zeros(x_val.size(0), 1, device=device, dtype=dtype)))
        try:
            lap_val = seg_adapt.base_model.grad_grad_trace_from_cache(mc_val)
        except Exception:
            lap_val = seg_adapt.base_model.grad_grad(x_val).diagonal(0, -2, -1).sum(-1)
        res_stats = residual_summary(lap_val - source_term(x_val))

        x_bc = BC_POINTS.to(device=device, dtype=dtype)
        bc_rmse = rmse(seg_adapt.forward(x_bc), exact_solution(x_bc))

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_l_shaped_geometry",
        "device": str(device),
        "seed": env_int("PINNACLE_POISSON2D_CG_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "epochs": MAX_EPOCHS,
            "outer_bounds": OUTER_BOUNDS,
            "cutout_bounds": CUTOUT_BOUNDS,
            "mode1": [MODE1_X, MODE1_Y],
            "mode2": [MODE2_X, MODE2_Y],
            "mode2_amp": MODE2_AMP,
        },
        "metrics": {
            "validation_l2re": val_l2re,
            "validation_rmse": val_rmse,
            "boundary_rmse": bc_rmse,
            "residual": res_stats,
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] validation L2RE = {val_l2re:.3e}")
    print(f"[{CASE_NAME}] boundary RMSE = {bc_rmse:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            xy_grid, mask = grid_eval_points(GRID_N)
            u_grid_pred = seg_adapt.forward(xy_grid).reshape(-1)
            u_grid_true = exact_solution(xy_grid).reshape(-1)
            err_grid = (u_grid_pred - u_grid_true).abs()

        pred_img = torch.full((GRID_N * GRID_N,), float("nan"), device=device, dtype=dtype)
        true_img = torch.full_like(pred_img, float("nan"))
        err_img = torch.full_like(pred_img, float("nan"))
        pred_img[mask] = u_grid_pred[mask]
        true_img[mask] = u_grid_true[mask]
        err_img[mask] = err_grid[mask]

        pred_img = pred_img.view(GRID_N, GRID_N).detach().cpu().numpy()
        true_img = true_img.view(GRID_N, GRID_N).detach().cpu().numpy()
        err_img = err_img.view(GRID_N, GRID_N).detach().cpu().numpy()

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, data, title in zip(
            axes,
            [true_img.T, pred_img.T, err_img.T],
            ["Exact", "Model", "|Error|"],
        ):
            im = ax.imshow(
                data,
                origin="lower",
                extent=[OUTER_BOUNDS[0], OUTER_BOUNDS[1], OUTER_BOUNDS[2], OUTER_BOUNDS[3]],
            )
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "poisson2d_cg_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
