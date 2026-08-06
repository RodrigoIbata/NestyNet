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
    corner_cut_cube_mask,
    sample_corner_cut_cube,
    sample_corner_cut_cube_boundary,
)
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Poisson3d-CG"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_POISSON3D_CG_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_POISSON3D_CG_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


OUTER_BOUNDS = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
CUTOUT_BOUNDS = (0.5, 1.0, 0.5, 1.0, 0.5, 1.0)
MODE1_X = env_int("PINNACLE_POISSON3D_CG_MODE1_X", 2)
MODE1_Y = env_int("PINNACLE_POISSON3D_CG_MODE1_Y", 2)
MODE1_Z = env_int("PINNACLE_POISSON3D_CG_MODE1_Z", 2)
MODE2_X = env_int("PINNACLE_POISSON3D_CG_MODE2_X", 4)
MODE2_Y = env_int("PINNACLE_POISSON3D_CG_MODE2_Y", 6)
MODE2_Z = env_int("PINNACLE_POISSON3D_CG_MODE2_Z", 8)
MODE2_AMP = env_float("PINNACLE_POISSON3D_CG_MODE2_AMP", 0.20)
NUM_SEGMENTS = env_int("PINNACLE_POISSON3D_CG_NUM_SEGMENTS", 32)
MODEL_SCALE = env_float("PINNACLE_POISSON3D_CG_MODEL_SCALE", 0.1)
N_COLLOCATION = env_int("PINNACLE_POISSON3D_CG_COLL", 8192)
N_BC = env_int("PINNACLE_POISSON3D_CG_N_BC", 1536)
PDE_WEIGHT = env_float("PINNACLE_POISSON3D_CG_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_POISSON3D_CG_BC_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_POISSON3D_CG_EPOCHS", 400)
PRINT_EVERY = env_int("PINNACLE_POISSON3D_CG_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_POISSON3D_CG_N_VAL", 4096)
GRID_N = env_int("PINNACLE_POISSON3D_CG_GRID_N", 96)
SUMMARY_PATH = EXAMPLE_DIR / "poisson3d_cg_summary.json"


def mode_field(xyz: torch.Tensor, mode_x: int, mode_y: int, mode_z: int) -> torch.Tensor:
    x = xyz[:, 0:1]
    y = xyz[:, 1:2]
    z = xyz[:, 2:3]
    return (
        torch.sin(float(mode_x) * math.pi * x)
        * torch.sin(float(mode_y) * math.pi * y)
        * torch.sin(float(mode_z) * math.pi * z)
    )


def eigenvalue(mode_x: int, mode_y: int, mode_z: int) -> float:
    return float((mode_x * mode_x + mode_y * mode_y + mode_z * mode_z) * (math.pi ** 2))


LAMBDA1 = eigenvalue(MODE1_X, MODE1_Y, MODE1_Z)
LAMBDA2 = eigenvalue(MODE2_X, MODE2_Y, MODE2_Z)


def exact_solution(xyz: torch.Tensor) -> torch.Tensor:
    return mode_field(xyz, MODE1_X, MODE1_Y, MODE1_Z) + MODE2_AMP * mode_field(
        xyz,
        MODE2_X,
        MODE2_Y,
        MODE2_Z,
    )


def source_term(xyz: torch.Tensor) -> torch.Tensor:
    return -LAMBDA1 * mode_field(xyz, MODE1_X, MODE1_Y, MODE1_Z) - MODE2_AMP * LAMBDA2 * mode_field(
        xyz,
        MODE2_X,
        MODE2_Y,
        MODE2_Z,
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


class Poisson3DComplexGeometry(nestynet.adaptors.PDESegmentedAdaptor):
    def __init__(self, kernel, **kw):
        super().__init__(kernel, **kw)
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        self._x = sample_corner_cut_cube(
            self.n_collocation,
            outer_bounds=OUTER_BOUNDS,
            cutout_bounds=CUTOUT_BOUNDS,
            device=device,
            dtype=self.dtype,
        )
        self._xbc = sample_corner_cut_cube_boundary(
            self.n_bc,
            outer_bounds=OUTER_BOUNDS,
            cutout_bounds=CUTOUT_BOUNDS,
            device=device,
            dtype=self.dtype,
        ) if self.bc_weight > 0.0 and self.n_bc > 0 else None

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
    provider = Poisson3DComplexGeometry(
        seg_adapt,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def slice_eval_points(z_value: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(OUTER_BOUNDS[0], OUTER_BOUNDS[1], GRID_N, device=device, dtype=dtype)
    y = torch.linspace(OUTER_BOUNDS[2], OUTER_BOUNDS[3], GRID_N, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    Z = torch.full_like(X, float(z_value))
    xyz = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)
    mask = corner_cut_cube_mask(xyz, outer_bounds=OUTER_BOUNDS, cutout_bounds=CUTOUT_BOUNDS)
    return xyz, mask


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
        x_val = sample_corner_cut_cube(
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

        x_bc = sample_corner_cut_cube_boundary(
            max(512, N_BC),
            outer_bounds=OUTER_BOUNDS,
            cutout_bounds=CUTOUT_BOUNDS,
            device=device,
            dtype=dtype,
        )
        bc_rmse = rmse(seg_adapt.forward(x_bc), exact_solution(x_bc))

        z_slices = [0.25, 0.75]
        slice_l2re: dict[str, float] = {}
        slice_rmse: dict[str, float] = {}
        for z_snap in z_slices:
            xyz_slice, mask = slice_eval_points(z_snap)
            pred = seg_adapt.forward(xyz_slice)[mask]
            true = exact_solution(xyz_slice)[mask]
            slice_l2re[f"{z_snap:.2f}"] = relative_l2_error(pred, true)
            slice_rmse[f"{z_snap:.2f}"] = rmse(pred, true)

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_3d_corner_cut_geometry",
        "device": str(device),
        "seed": env_int("PINNACLE_POISSON3D_CG_SEED", 42),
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
            "mode1": [MODE1_X, MODE1_Y, MODE1_Z],
            "mode2": [MODE2_X, MODE2_Y, MODE2_Z],
            "mode2_amp": MODE2_AMP,
        },
        "metrics": {
            "validation_l2re": val_l2re,
            "validation_rmse": val_rmse,
            "boundary_rmse": bc_rmse,
            "slice_l2re": slice_l2re,
            "slice_rmse": slice_rmse,
            "residual": res_stats,
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] validation L2RE = {val_l2re:.3e}")
    print(f"[{CASE_NAME}] boundary RMSE = {bc_rmse:.3e}")
    print(f"[{CASE_NAME}] z=0.25 slice L2RE = {slice_l2re['0.25']:.3e}")
    print(f"[{CASE_NAME}] z=0.75 slice L2RE = {slice_l2re['0.75']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            xyz_a, mask_a = slice_eval_points(0.25)
            xyz_b, mask_b = slice_eval_points(0.75)
            ua_pred = seg_adapt.forward(xyz_a).reshape(-1)
            ua_true = exact_solution(xyz_a).reshape(-1)
            ub_pred = seg_adapt.forward(xyz_b).reshape(-1)
            ub_true = exact_solution(xyz_b).reshape(-1)

        def _masked_image(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            pred_img = torch.full((GRID_N * GRID_N,), float("nan"), device=device, dtype=dtype)
            true_img = torch.full_like(pred_img, float("nan"))
            err_img = torch.full_like(pred_img, float("nan"))
            pred_img[mask] = pred[mask]
            true_img[mask] = true[mask]
            err_img[mask] = (pred - true).abs()[mask]
            return pred_img.view(GRID_N, GRID_N), true_img.view(GRID_N, GRID_N), err_img.view(GRID_N, GRID_N)

        ua_pred_img, ua_true_img, ua_err_img = _masked_image(ua_pred, ua_true, mask_a)
        ub_pred_img, ub_true_img, ub_err_img = _masked_image(ub_pred, ub_true, mask_b)

        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        panels = [
            (ua_true_img.T, "Exact z=0.25"),
            (ua_pred_img.T, "Model z=0.25"),
            (ua_err_img.T, "|Error| z=0.25"),
            (ub_true_img.T, "Exact z=0.75"),
            (ub_pred_img.T, "Model z=0.75"),
            (ub_err_img.T, "|Error| z=0.75"),
        ]
        for ax, (data, title) in zip(axes.reshape(-1), panels):
            im = ax.imshow(
                data.detach().cpu().numpy(),
                origin="lower",
                extent=[OUTER_BOUNDS[0], OUTER_BOUNDS[1], OUTER_BOUNDS[2], OUTER_BOUNDS[3]],
            )
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "poisson3d_cg_slices.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
