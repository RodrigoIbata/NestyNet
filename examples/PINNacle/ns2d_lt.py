# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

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
from ns2d_common import NS2DAutogradProvider, fd_ns_operator, manufactured_ns_fields

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "NS2d-LT"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_NS2D_LT_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_NS2D_LT_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_NS2D_LT_NUM_SEGMENTS", 8)
MODEL_SCALE = env_float("PINNACLE_NS2D_LT_MODEL_SCALE", 0.1)
NU = env_float("PINNACLE_NS2D_LT_NU", 0.015)
T_MAX = env_float("PINNACLE_NS2D_LT_T_MAX", 4.0)
STREAM_DECAY = env_float("PINNACLE_NS2D_LT_STREAM_DECAY", 0.15)
PRESSURE_DECAY = env_float("PINNACLE_NS2D_LT_PRESSURE_DECAY", 0.10)
MODE1_AMP = env_float("PINNACLE_NS2D_LT_MODE1_AMP", 0.16)
MODE1_X = env_int("PINNACLE_NS2D_LT_MODE1_X", 1)
MODE1_Y = env_int("PINNACLE_NS2D_LT_MODE1_Y", 1)
MODE2_AMP = env_float("PINNACLE_NS2D_LT_MODE2_AMP", 0.06)
MODE2_X = env_int("PINNACLE_NS2D_LT_MODE2_X", 3)
MODE2_Y = env_int("PINNACLE_NS2D_LT_MODE2_Y", 2)
PRESSURE_AMP = env_float("PINNACLE_NS2D_LT_PRESSURE_AMP", 0.10)
PRESSURE_MODE_X = env_int("PINNACLE_NS2D_LT_PRESSURE_MODE_X", 2)
PRESSURE_MODE_Y = env_int("PINNACLE_NS2D_LT_PRESSURE_MODE_Y", 1)
N_COLLOCATION = env_int("PINNACLE_NS2D_LT_COLL", 768)
N_BC = env_int("PINNACLE_NS2D_LT_N_BC", 384)
N_IC = env_int("PINNACLE_NS2D_LT_N_IC", 384)
PDE_WEIGHT = env_float("PINNACLE_NS2D_LT_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_NS2D_LT_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_NS2D_LT_IC_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_NS2D_LT_EPOCHS", 120)
PRINT_EVERY = env_int("PINNACLE_NS2D_LT_PRINT_EVERY", 10)
FD_EPS_X = env_float("PINNACLE_NS2D_LT_FD_EPS_X", 1e-2)
FD_EPS_Y = env_float("PINNACLE_NS2D_LT_FD_EPS_Y", 1e-2)
FD_EPS_T = env_float("PINNACLE_NS2D_LT_FD_EPS_T", 1e-2)
N_VAL = env_int("PINNACLE_NS2D_LT_N_VAL", 2048)
GRID_N = env_int("PINNACLE_NS2D_LT_GRID_N", 96)
SUMMARY_PATH = EXAMPLE_DIR / "ns2d_lt_summary.json"


STREAM_MODES = (
    (MODE1_AMP, MODE1_X, MODE1_Y),
    (MODE2_AMP, MODE2_X, MODE2_Y),
)


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    return manufactured_ns_fields(
        xt,
        stream_modes=STREAM_MODES,
        stream_decay_rate=STREAM_DECAY,
        pressure_amp=PRESSURE_AMP,
        pressure_mode_x=PRESSURE_MODE_X,
        pressure_mode_y=PRESSURE_MODE_Y,
        pressure_decay_rate=PRESSURE_DECAY,
    )


def source_term(xt: torch.Tensor) -> torch.Tensor:
    return fd_ns_operator(
        exact_solution,
        xt,
        nu=NU,
        fd_eps_x=FD_EPS_X,
        fd_eps_y=FD_EPS_Y,
        fd_eps_t=FD_EPS_T,
    )


def fd_pde_residual(model_fn, xt: torch.Tensor) -> torch.Tensor:
    return fd_ns_operator(
        model_fn,
        xt,
        nu=NU,
        fd_eps_x=FD_EPS_X,
        fd_eps_y=FD_EPS_Y,
        fd_eps_t=FD_EPS_T,
    ) - source_term(xt)


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xy = sample_hypercube(int(n), dim=2, device=device, dtype=dtype)
    xy[:, 0] = float(FD_EPS_X) + (1.0 - 2.0 * float(FD_EPS_X)) * xy[:, 0]
    xy[:, 1] = float(FD_EPS_Y) + (1.0 - 2.0 * float(FD_EPS_Y)) * xy[:, 1]
    t_lo = float(FD_EPS_T)
    t_hi = float(T_MAX) - float(FD_EPS_T)
    if t_hi <= t_lo:
        t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    else:
        t = t_lo + (t_hi - t_lo) * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([xy, t], dim=1)


def sample_boundary_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xy = sample_hypercube_boundary(int(n), dim=2, device=device, dtype=dtype)
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([xy, t], dim=1)


def sample_ic_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xy = sample_hypercube(int(n), dim=2, device=device, dtype=dtype)
    t = torch.zeros(int(n), 1, device=device, dtype=dtype)
    return torch.cat([xy, t], dim=1)


def grid_slice(t_value: float) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, GRID_N, device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, GRID_N, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    T = torch.full_like(X, float(t_value))
    return torch.stack([X.reshape(-1), Y.reshape(-1), T.reshape(-1)], dim=1)


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    3,
    3,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)


def ns_factory(_optim):
    provider = NS2DAutogradProvider(
        model,
        sample_xt=sample_xt,
        sample_boundary_xt=sample_boundary_xt,
        sample_ic_xt=sample_ic_xt,
        exact_solution=exact_solution,
        pde_residual=fd_pde_residual,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        n_ic=N_IC,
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
    optim = Predictive_LM_Optimizer(params, [ns_factory], cfg=cfg)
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
        pred = model(x_val)
        true = exact_solution(x_val)
        joint_l2re = relative_l2_error(pred, true)
        velocity_l2re = relative_l2_error(pred[:, :2], true[:, :2])
        pressure_l2re = relative_l2_error(pred[:, 2:3], true[:, 2:3])
        joint_rmse = rmse(pred, true)

        x_bc = sample_boundary_xt(max(256, N_BC), device=device, dtype=dtype)
        bc_rmse = rmse(model(x_bc)[:, :2], exact_solution(x_bc)[:, :2])

        x_ic = sample_ic_xt(max(256, N_IC), device=device, dtype=dtype)
        ic_rmse = rmse(model(x_ic), exact_solution(x_ic))

        x_res = sample_xt(max(512, N_VAL // 2), device=device, dtype=dtype)
        res_stats = residual_summary(fd_pde_residual(model, x_res))

        time_slices = [0.0, 0.25 * T_MAX, 0.5 * T_MAX, 0.75 * T_MAX, T_MAX]
        l2re_by_time: dict[str, dict[str, float]] = {}
        for t_snap in time_slices:
            xt_slice = grid_slice(t_snap)
            pred_slice = model(xt_slice)
            true_slice = exact_solution(xt_slice)
            key = f"{t_snap:.2f}"
            l2re_by_time[key] = {
                "joint": relative_l2_error(pred_slice, true_slice),
                "velocity": relative_l2_error(pred_slice[:, :2], true_slice[:, :2]),
                "pressure": relative_l2_error(pred_slice[:, 2:3], true_slice[:, 2:3]),
            }

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_ns2d_long_time",
        "device": str(device),
        "seed": env_int("PINNACLE_NS2D_LT_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "nu": NU,
            "t_max": T_MAX,
            "stream_decay": STREAM_DECAY,
            "pressure_decay": PRESSURE_DECAY,
            "stream_modes": [list(mode) for mode in STREAM_MODES],
            "pressure_amp": PRESSURE_AMP,
            "pressure_mode": [PRESSURE_MODE_X, PRESSURE_MODE_Y],
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "epochs": MAX_EPOCHS,
            "fd_eps_x": FD_EPS_X,
            "fd_eps_y": FD_EPS_Y,
            "fd_eps_t": FD_EPS_T,
        },
        "metrics": {
            "validation_joint_l2re": joint_l2re,
            "validation_velocity_l2re": velocity_l2re,
            "validation_pressure_l2re": pressure_l2re,
            "validation_joint_rmse": joint_rmse,
            "boundary_velocity_rmse": bc_rmse,
            "initial_joint_rmse": ic_rmse,
            "l2re_by_time": l2re_by_time,
            "residual": res_stats,
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] velocity L2RE = {velocity_l2re:.3e}")
    print(f"[{CASE_NAME}] pressure L2RE = {pressure_l2re:.3e}")
    print(f"[{CASE_NAME}] boundary velocity RMSE = {bc_rmse:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        t_plot = T_MAX
        with torch.no_grad():
            xt_plot = grid_slice(t_plot)
            pred = model(xt_plot).reshape(GRID_N, GRID_N, 3)
            true = exact_solution(xt_plot).reshape(GRID_N, GRID_N, 3)
            err = (pred - true).abs()

        fig, axes = plt.subplots(3, 3, figsize=(12, 10))
        titles = ["Exact", "Model", "|Error|"]
        components = ["u", "v", "p"]
        for row, comp_idx in enumerate((0, 1, 2)):
            arrays = [true[:, :, comp_idx], pred[:, :, comp_idx], err[:, :, comp_idx]]
            for ax, data, title in zip(axes[row], arrays, titles):
                im = ax.imshow(
                    data.T.detach().cpu().numpy(),
                    origin="lower",
                    extent=[0.0, 1.0, 0.0, 1.0],
                )
                ax.set_title(f"{components[row]} {title} @ t={t_plot:.2f}")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "ns2d_lt_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
