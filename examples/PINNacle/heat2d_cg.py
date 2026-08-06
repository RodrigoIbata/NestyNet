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
    sample_l_shape_boundary,
)
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Heat2d-CG"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_HEAT2D_CG_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_HEAT2D_CG_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


OUTER_BOUNDS = (0.0, 1.0, 0.0, 1.0)
CUTOUT_BOUNDS = (0.5, 1.0, 0.5, 1.0)
MODE1_X = env_int("PINNACLE_HEAT2D_CG_MODE1_X", 2)
MODE1_Y = env_int("PINNACLE_HEAT2D_CG_MODE1_Y", 2)
MODE2_X = env_int("PINNACLE_HEAT2D_CG_MODE2_X", 6)
MODE2_Y = env_int("PINNACLE_HEAT2D_CG_MODE2_Y", 4)
MODE2_AMP = env_float("PINNACLE_HEAT2D_CG_MODE2_AMP", 0.25)
NUM_SEGMENTS = env_int("PINNACLE_HEAT2D_CG_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_HEAT2D_CG_MODEL_SCALE", 0.1)
ALPHA = env_float("PINNACLE_HEAT2D_CG_ALPHA", 0.003)
T_MAX = env_float("PINNACLE_HEAT2D_CG_T_MAX", 1.0)
N_COLLOCATION = env_int("PINNACLE_HEAT2D_CG_COLL", 4096)
N_BC = env_int("PINNACLE_HEAT2D_CG_N_BC", 768)
N_IC = env_int("PINNACLE_HEAT2D_CG_N_IC", 768)
PDE_WEIGHT = env_float("PINNACLE_HEAT2D_CG_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_HEAT2D_CG_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_HEAT2D_CG_IC_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_HEAT2D_CG_EPOCHS", 400)
PRINT_EVERY = env_int("PINNACLE_HEAT2D_CG_PRINT_EVERY", 25)
N_PER_SEGMENT = env_int("PINNACLE_HEAT2D_CG_N_PER_SEGMENT", 128)
N_VAL = env_int("PINNACLE_HEAT2D_CG_N_VAL", 4096)
GRID_N = env_int("PINNACLE_HEAT2D_CG_GRID_N", 160)
SUMMARY_PATH = EXAMPLE_DIR / "heat2d_cg_summary.json"


def mode_field(xy: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(float(mode_x) * math.pi * x) * torch.sin(float(mode_y) * math.pi * y)


def eigenvalue(mode_x: int, mode_y: int) -> float:
    return float((mode_x * mode_x + mode_y * mode_y) * (math.pi ** 2))


LAMBDA1 = eigenvalue(MODE1_X, MODE1_Y)
LAMBDA2 = eigenvalue(MODE2_X, MODE2_Y)


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    t = xt[:, 2:3]
    term1 = torch.exp(-(ALPHA * LAMBDA1) * t) * mode_field(xt[:, :2], MODE1_X, MODE1_Y)
    term2 = MODE2_AMP * torch.exp(-(ALPHA * LAMBDA2) * t) * mode_field(xt[:, :2], MODE2_X, MODE2_Y)
    return term1 + term2


def initial_condition(x_ic: torch.Tensor) -> torch.Tensor:
    return mode_field(x_ic[:, :2], MODE1_X, MODE1_Y) + MODE2_AMP * mode_field(
        x_ic[:, :2],
        MODE2_X,
        MODE2_Y,
    )


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_l_shape(
        int(n),
        outer_bounds=OUTER_BOUNDS,
        cutout_bounds=CUTOUT_BOUNDS,
        device=device,
        dtype=dtype,
    )
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def sample_boundary_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_l_shape_boundary(
        int(n),
        outer_bounds=OUTER_BOUNDS,
        cutout_bounds=CUTOUT_BOUNDS,
        device=device,
        dtype=dtype,
    )
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def grid_slice(t_value: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(OUTER_BOUNDS[0], OUTER_BOUNDS[1], GRID_N, device=device, dtype=dtype)
    y = torch.linspace(OUTER_BOUNDS[2], OUTER_BOUNDS[3], GRID_N, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    mask = l_shape_mask(xy, outer_bounds=OUTER_BOUNDS, cutout_bounds=CUTOUT_BOUNDS)
    t = torch.full((xy.size(0), 1), float(t_value), device=device, dtype=dtype)
    xt = torch.cat([xy, t], dim=1)
    return xt, mask


BOUNDARY_GRID = l_shape_boundary_points(
    outer_bounds=OUTER_BOUNDS,
    cutout_bounds=CUTOUT_BOUNDS,
    n_per_segment=N_PER_SEGMENT,
    device=torch.device("cpu"),
    dtype=torch.float64,
)


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    3,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)
seg_adapt = nestynet.adaptors.SegmentedAdaptor(
    model,
    segments=torch.arange(NUM_SEGMENTS, device=device),
)


class Heat2DComplexGeometry(nestynet.adaptors.TimePDESegmentedAdaptor):
    def __init__(self, kernel, *, n_ic_points: int, **kw):
        super().__init__(kernel, time_axis=2, **kw)
        self.n_ic_points = int(n_ic_points)
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        self._x = sample_xt(self.n_collocation, device=device, dtype=self.dtype)
        self._xbc = sample_boundary_xt(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        if self.ic_weight > 0.0 and self.n_ic_points > 0:
            x_ic = sample_l_shape(
                self.n_ic_points,
                outer_bounds=OUTER_BOUNDS,
                cutout_bounds=CUTOUT_BOUNDS,
                device=device,
                dtype=self.dtype,
            )
            t_ic = torch.zeros(self.n_ic_points, 1, device=device, dtype=self.dtype)
            self._xic = torch.cat([x_ic, t_ic], dim=1)
        else:
            self._xic = None

    def pde_residual(self, x, mc):
        grad = self.base_model.grad(x)
        H = self.base_model.grad_grad(x)
        u_t = grad[:, :, 2]
        lap = H[:, :, 0, 0] + H[:, :, 1, 1]
        return u_t - ALPHA * lap

    def ic_target(self, x_ic):
        return initial_condition(x_ic)

    def bc_target(self, x_bc):
        return exact_solution(x_bc)

    def diag(self, cache, out_dim=None, **kw):
        return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        return self._dense_by_jvp(cache, out_dim)


def heat_factory(_optim):
    provider = Heat2DComplexGeometry(
        seg_adapt,
        n_ic_points=N_IC,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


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
    optim = Predictive_LM_Optimizer(params, [heat_factory], cfg=cfg)
    final_loss = None
    for epoch in range(MAX_EPOCHS):
        final_loss, _ = optim.step()
        if epoch % PRINT_EVERY == 0:
            print(f"[{CASE_NAME}] {epoch:5d}  chi2 = {final_loss:.3e}")
        if optim.state["halt"]:
            break
    wall_s = time.perf_counter() - t0

    with torch.no_grad():
        x_val = sample_xt(N_VAL, device=device, dtype=dtype)
        u_pred = seg_adapt.forward(x_val)
        u_true = exact_solution(x_val)
        val_l2re = relative_l2_error(u_pred, u_true)
        val_rmse = rmse(u_pred, u_true)

        grad_val = model.base_model.grad(x_val)
        H_val = model.base_model.grad_grad(x_val)
        r_val = grad_val[:, :, 2] - ALPHA * (H_val[:, :, 0, 0] + H_val[:, :, 1, 1])
        res_stats = residual_summary(r_val)

        x_ic = sample_l_shape(
            max(256, N_IC),
            outer_bounds=OUTER_BOUNDS,
            cutout_bounds=CUTOUT_BOUNDS,
            device=device,
            dtype=dtype,
        )
        xt_ic = torch.cat([x_ic, torch.zeros(x_ic.size(0), 1, device=device, dtype=dtype)], dim=1)
        ic_rmse = rmse(seg_adapt.forward(xt_ic), initial_condition(xt_ic))

        boundary_xy = BOUNDARY_GRID.to(device=device, dtype=dtype)
        boundary_t = T_MAX * torch.rand(boundary_xy.size(0), 1, device=device, dtype=dtype)
        xt_bc = torch.cat([boundary_xy, boundary_t], dim=1)
        bc_rmse = rmse(seg_adapt.forward(xt_bc), exact_solution(xt_bc))

        time_slices = [0.0, 0.25 * T_MAX, 0.50 * T_MAX, T_MAX]
        l2re_by_time: dict[str, float] = {}
        for t_snap in time_slices:
            xt_slice, mask = grid_slice(t_snap)
            pred = seg_adapt.forward(xt_slice)[mask]
            true = exact_solution(xt_slice)[mask]
            l2re_by_time[f"{t_snap:.2f}"] = relative_l2_error(pred, true)

        xt_final, mask_final = grid_slice(T_MAX)
        final_time_l2re = relative_l2_error(seg_adapt.forward(xt_final)[mask_final], exact_solution(xt_final)[mask_final])

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_l_shaped_time_dependent",
        "device": str(device),
        "seed": env_int("PINNACLE_HEAT2D_CG_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "alpha": ALPHA,
            "t_max": T_MAX,
            "mode1": [MODE1_X, MODE1_Y],
            "mode2": [MODE2_X, MODE2_Y],
            "mode2_amp": MODE2_AMP,
            "outer_bounds": OUTER_BOUNDS,
            "cutout_bounds": CUTOUT_BOUNDS,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "epochs": MAX_EPOCHS,
        },
        "metrics": {
            "validation_l2re": val_l2re,
            "validation_rmse": val_rmse,
            "ic_rmse": ic_rmse,
            "bc_rmse": bc_rmse,
            "final_time_l2re": final_time_l2re,
            "l2re_by_time": l2re_by_time,
            "residual": res_stats,
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] validation L2RE = {val_l2re:.3e}")
    print(f"[{CASE_NAME}] final-time L2RE = {final_time_l2re:.3e}")
    print(f"[{CASE_NAME}] ic RMSE = {ic_rmse:.3e}")
    print(f"[{CASE_NAME}] bc RMSE = {bc_rmse:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            xt_plot, mask = grid_slice(T_MAX)
            u_plot_pred = seg_adapt.forward(xt_plot).reshape(-1)
            u_plot_true = exact_solution(xt_plot).reshape(-1)
            err_plot = (u_plot_pred - u_plot_true).abs()

        pred_img = torch.full((GRID_N * GRID_N,), float("nan"), device=device, dtype=dtype)
        true_img = torch.full_like(pred_img, float("nan"))
        err_img = torch.full_like(pred_img, float("nan"))
        pred_img[mask] = u_plot_pred[mask]
        true_img[mask] = u_plot_true[mask]
        err_img[mask] = err_plot[mask]

        pred_img = pred_img.view(GRID_N, GRID_N).detach().cpu().numpy()
        true_img = true_img.view(GRID_N, GRID_N).detach().cpu().numpy()
        err_img = err_img.view(GRID_N, GRID_N).detach().cpu().numpy()

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, data, title in zip(
            axes,
            [true_img.T, pred_img.T, err_img.T],
            [f"Exact t={T_MAX:.2f}", f"Model t={T_MAX:.2f}", "|Error|"],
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
        out_path = EXAMPLE_DIR / "heat2d_cg_final_time.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
