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
from geometry import sample_hypercube, sample_hypercube_boundary
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Poisson2d-MS"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_POISSON2D_MS_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_POISSON2D_MS_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_POISSON2D_MS_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_POISSON2D_MS_MODEL_SCALE", 0.1)
HIGH_MODE_AMP = env_float("PINNACLE_POISSON2D_MS_HIGH_AMP", 0.20)
LOW_MODE_X = env_int("PINNACLE_POISSON2D_MS_LOW_MODE_X", 1)
LOW_MODE_Y = env_int("PINNACLE_POISSON2D_MS_LOW_MODE_Y", 1)
HIGH_MODE_X = env_int("PINNACLE_POISSON2D_MS_HIGH_MODE_X", 7)
HIGH_MODE_Y = env_int("PINNACLE_POISSON2D_MS_HIGH_MODE_Y", 7)
N_COLLOCATION = env_int("PINNACLE_POISSON2D_MS_COLL", 4096)
N_BC = env_int("PINNACLE_POISSON2D_MS_N_BC", 1024)
PDE_WEIGHT = env_float("PINNACLE_POISSON2D_MS_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_POISSON2D_MS_BC_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_POISSON2D_MS_EPOCHS", 400)
PRINT_EVERY = env_int("PINNACLE_POISSON2D_MS_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_POISSON2D_MS_N_VAL", 4096)
GRID_N = env_int("PINNACLE_POISSON2D_MS_GRID_N", 192)
SUMMARY_PATH = EXAMPLE_DIR / "poisson2d_ms_summary.json"


def mode_field(xy: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(float(mode_x) * math.pi * x) * torch.sin(float(mode_y) * math.pi * y)


def eigenvalue(mode_x: int, mode_y: int) -> float:
    return float((mode_x * mode_x + mode_y * mode_y) * (math.pi ** 2))


LOW_EIGEN = eigenvalue(LOW_MODE_X, LOW_MODE_Y)
HIGH_EIGEN = eigenvalue(HIGH_MODE_X, HIGH_MODE_Y)


def low_component(xy: torch.Tensor) -> torch.Tensor:
    return mode_field(xy, LOW_MODE_X, LOW_MODE_Y)


def high_component(xy: torch.Tensor) -> torch.Tensor:
    return HIGH_MODE_AMP * mode_field(xy, HIGH_MODE_X, HIGH_MODE_Y)


def exact_solution(xy: torch.Tensor) -> torch.Tensor:
    return low_component(xy) + high_component(xy)


def source_term(xy: torch.Tensor) -> torch.Tensor:
    return -LOW_EIGEN * low_component(xy) - HIGH_EIGEN * high_component(xy)


def grid_eval_points(n: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, int(n), device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, int(n), device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    return torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)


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


class Poisson2DMSProvider(nestynet.adaptors.PDESegmentedAdaptor):
    def __init__(self, kernel, **kw):
        super().__init__(kernel, **kw)
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        self._x = sample_hypercube(
            self.n_collocation,
            dim=2,
            device=device,
            dtype=self.dtype,
        )
        self._xbc = sample_hypercube_boundary(
            self.n_bc,
            dim=2,
            device=device,
            dtype=self.dtype,
        ) if self.bc_weight > 0.0 and self.n_bc > 0 else None

    def pde_residual(self, x, mc):
        try:
            lap = self.Kern._get("grad_grad_trace_from_cache")(mc)
        except Exception:
            lap = self.base_model.grad_grad(x).diagonal(0, -2, -1).sum(-1)
        return lap - source_term(x)

    def bc_target(self, x_bc):
        return exact_solution(x_bc)


def poisson_factory(_optim):
    provider = Poisson2DMSProvider(
        seg_adapt,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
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
        x_val = sample_hypercube(
            N_VAL,
            dim=2,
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

        x_bc = sample_hypercube_boundary(
            max(256, N_BC),
            dim=2,
            device=device,
            dtype=dtype,
        )
        bc_rmse = rmse(seg_adapt.forward(x_bc), exact_solution(x_bc))

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_multiscale_poisson",
        "device": str(device),
        "seed": env_int("PINNACLE_POISSON2D_MS_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "high_mode_amp": HIGH_MODE_AMP,
            "low_mode": [LOW_MODE_X, LOW_MODE_Y],
            "high_mode": [HIGH_MODE_X, HIGH_MODE_Y],
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "epochs": MAX_EPOCHS,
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
            xy_grid = grid_eval_points(GRID_N)
            u_grid_pred = seg_adapt.forward(xy_grid).reshape(GRID_N, GRID_N)
            u_grid_true = exact_solution(xy_grid).reshape(GRID_N, GRID_N)
            err_grid = (u_grid_pred - u_grid_true).abs()

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, data, title in zip(
            axes,
            [u_grid_true.T, u_grid_pred.T, err_grid.T],
            ["Exact", "Model", "|Error|"],
        ):
            im = ax.imshow(
                data.detach().cpu().numpy(),
                origin="lower",
                extent=[0.0, 1.0, 0.0, 1.0],
            )
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "poisson2d_ms_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
