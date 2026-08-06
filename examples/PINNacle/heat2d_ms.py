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
from geometry import sample_hypercube, sample_hypercube_boundary
from metrics import relative_l2_error, residual_summary, rmse
from official_assets import load_official_comsol_grid_table, official_repo_status

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Heat2d-MS"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_HEAT2D_MS_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_HEAT2D_MS_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_HEAT2D_MS_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_HEAT2D_MS_MODEL_SCALE", 0.1)
ALPHA_X = env_float("PINNACLE_HEAT2D_MS_ALPHA_X", 1.0 / ((500.0 * math.pi) ** 2))
ALPHA_Y = env_float("PINNACLE_HEAT2D_MS_ALPHA_Y", 1.0 / (math.pi ** 2))
T_MAX = env_float("PINNACLE_HEAT2D_MS_T_MAX", 5.0)
INIT_FREQ_X = env_float("PINNACLE_HEAT2D_MS_INIT_FREQ_X", 20.0 * math.pi)
INIT_FREQ_Y = env_float("PINNACLE_HEAT2D_MS_INIT_FREQ_Y", math.pi)
N_COLLOCATION = env_int("PINNACLE_HEAT2D_MS_COLL", 4096)
N_BC = env_int("PINNACLE_HEAT2D_MS_N_BC", 768)
N_IC = env_int("PINNACLE_HEAT2D_MS_N_IC", 768)
PDE_WEIGHT = env_float("PINNACLE_HEAT2D_MS_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_HEAT2D_MS_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_HEAT2D_MS_IC_WEIGHT", 20.0)
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_HEAT2D_MS_OPT_SCHEDULE",
    os.environ.get("PINNACLE_HEAT2D_MS_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
LM_EPOCHS = env_int("PINNACLE_HEAT2D_MS_LM_EPOCHS", env_int("PINNACLE_HEAT2D_MS_EPOCHS", 400))
ADAM_EPOCHS = env_int("PINNACLE_HEAT2D_MS_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_HEAT2D_MS_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_HEAT2D_MS_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_HEAT2D_MS_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_HEAT2D_MS_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_HEAT2D_MS_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_HEAT2D_MS_N_VAL", 4096)
GRID_N = env_int("PINNACLE_HEAT2D_MS_GRID_N", 128)
SUMMARY_PATH = EXAMPLE_DIR / "heat2d_ms_summary.json"
REF_FILENAME = "heat_multiscale.dat"


def mode_field(xy: torch.Tensor) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(INIT_FREQ_X * x) * torch.sin(INIT_FREQ_Y * y)


HEAT_DECAY = (ALPHA_X * (INIT_FREQ_X ** 2)) + (ALPHA_Y * (INIT_FREQ_Y ** 2))


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    t = xt[:, 2:3]
    return torch.exp(-HEAT_DECAY * t) * mode_field(xt[:, :2])


def initial_condition(x_ic: torch.Tensor) -> torch.Tensor:
    return mode_field(x_ic[:, :2])


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_hypercube(int(n), dim=2, device=device, dtype=dtype)
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def sample_boundary_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_hypercube_boundary(int(n), dim=2, device=device, dtype=dtype)
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def grid_slice(t_value: float) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, GRID_N, device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, GRID_N, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    T = torch.full_like(X, float(t_value))
    return torch.stack([X.reshape(-1), Y.reshape(-1), T.reshape(-1)], dim=1)


def load_reference_table(*, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, list[float], torch.Tensor]:
    xy_ref_np, times_np, values_np = load_official_comsol_grid_table(REF_FILENAME, spatial_dim=2)
    xy_ref = torch.as_tensor(xy_ref_np, device=device, dtype=dtype)
    values = torch.as_tensor(values_np, device=device, dtype=dtype)
    times = [float(t) for t in times_np.tolist()]
    return xy_ref, times, values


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


class Heat2DMSProvider(nestynet.adaptors.TimePDESegmentedAdaptor):
    def __init__(self, kernel, *, n_ic_points: int, **kw):
        super().__init__(kernel, time_axis=2, **kw)
        self.n_ic_points = int(n_ic_points)
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        self._x = sample_xt(self.n_collocation, device=device, dtype=self.dtype)
        self._xbc = sample_boundary_xt(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        if self.ic_weight > 0.0 and self.n_ic_points > 0:
            x_ic = sample_hypercube(self.n_ic_points, dim=2, device=device, dtype=self.dtype)
            t_ic = torch.zeros(self.n_ic_points, 1, device=device, dtype=self.dtype)
            self._xic = torch.cat([x_ic, t_ic], dim=1)
        else:
            self._xic = None

    def pde_residual(self, x, mc):
        grad = self.base_model.grad(x)
        H = self.base_model.grad_grad(x)
        u_t = grad[:, :, 2]
        u_xx = H[:, :, 0, 0]
        u_yy = H[:, :, 1, 1]
        return u_t - ALPHA_X * u_xx - ALPHA_Y * u_yy

    def ic_target(self, x_ic):
        return initial_condition(x_ic)

    def bc_target(self, x_bc):
        return exact_solution(x_bc)

    def diag(self, cache, out_dim=None, **kw):
        return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        return self._dense_by_jvp(cache, out_dim)


def heat_factory(_optim):
    provider = Heat2DMSProvider(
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


def evaluate_metrics(
    *,
    x_val: torch.Tensor,
    xt_ic: torch.Tensor,
    xt_bc: torch.Tensor,
    xy_ref: torch.Tensor,
    ref_times: list[float],
    ref_values: torch.Tensor,
) -> dict[str, float | dict[str, float]]:
    with torch.no_grad():
        u_pred = seg_adapt.forward(x_val)
        u_true = exact_solution(x_val)
        exact_val_l2re = relative_l2_error(u_pred, u_true)
        exact_val_rmse = rmse(u_pred, u_true)

        grad_val = model.base_model.grad(x_val)
        H_val = model.base_model.grad_grad(x_val)
        r_val = grad_val[:, :, 2] - ALPHA_X * H_val[:, :, 0, 0] - ALPHA_Y * H_val[:, :, 1, 1]
        res_stats = residual_summary(r_val)

        ic_rmse = rmse(seg_adapt.forward(xt_ic), initial_condition(xt_ic))
        bc_rmse = rmse(seg_adapt.forward(xt_bc), exact_solution(xt_bc))

        l2re_snapshots: dict[str, float] = {}
        rmse_snapshots: dict[str, float] = {}
        sum_sq_err = 0.0
        sum_sq_true = 0.0
        for idx, t_snap in enumerate(ref_times):
            xt_ref = torch.cat(
                [
                    xy_ref,
                    torch.full((xy_ref.size(0), 1), float(t_snap), device=device, dtype=dtype),
                ],
                dim=1,
            )
            pred = seg_adapt.forward(xt_ref)
            true = ref_values[:, idx : idx + 1]
            err = pred - true
            l2re_snapshots[f"{t_snap:.2f}"] = relative_l2_error(pred, true)
            rmse_snapshots[f"{t_snap:.2f}"] = rmse(pred, true)
            sum_sq_err += float((err * err).sum().item())
            sum_sq_true += float((true * true).sum().item())

        val_l2re = math.sqrt(sum_sq_err / max(sum_sq_true, 1e-30))
        val_rmse = math.sqrt(sum_sq_err / max(ref_values.numel(), 1))
        mean_l2re_snapshots = float(np.mean(list(l2re_snapshots.values()))) if l2re_snapshots else float("nan")

        time_slices = [0.0, 0.10 * T_MAX, 0.50 * T_MAX, T_MAX]
        l2re_by_time: dict[str, float] = {}
        rmse_by_time: dict[str, float] = {}
        for t_snap in time_slices:
            xt_slice = grid_slice(t_snap)
            pred = seg_adapt.forward(xt_slice)
            true = exact_solution(xt_slice)
            l2re_by_time[f"{t_snap:.2f}"] = relative_l2_error(pred, true)
            rmse_by_time[f"{t_snap:.2f}"] = rmse(pred, true)

        xt_early = grid_slice(0.0)
        xt_final = grid_slice(T_MAX)
        early_rmse = rmse(seg_adapt.forward(xt_early), exact_solution(xt_early))
        final_rmse = rmse(seg_adapt.forward(xt_final), exact_solution(xt_final))

    return {
        "validation_l2re": val_l2re,
        "validation_rmse": val_rmse,
        "mean_l2re_snapshots": mean_l2re_snapshots,
        "exact_validation_l2re": exact_val_l2re,
        "exact_validation_rmse": exact_val_rmse,
        "ic_rmse": ic_rmse,
        "bc_rmse": bc_rmse,
        "early_time_rmse": early_rmse,
        "final_time_rmse": final_rmse,
        "l2re_by_time": l2re_by_time,
        "rmse_by_time": rmse_by_time,
        "official_l2re_by_time": l2re_snapshots,
        "official_rmse_by_time": rmse_snapshots,
        "residual": res_stats,
    }


def main() -> int:
    params = list(model.parameters())
    t0 = time.perf_counter()
    residual_module = heat_factory(None)
    x_val = sample_xt(N_VAL, device=device, dtype=dtype)
    x_ic = sample_hypercube(max(256, N_IC), dim=2, device=device, dtype=dtype)
    xt_ic = torch.cat([x_ic, torch.zeros(x_ic.size(0), 1, device=device, dtype=dtype)], dim=1)
    xt_bc = sample_boundary_xt(max(256, N_BC), device=device, dtype=dtype)
    xy_ref, ref_times, ref_values = load_reference_table(device=device, dtype=dtype)

    adam_final_loss = None
    adam_stage_metrics = None
    adam_continue_loss = None
    adam_continue_metrics = None
    adam_prefix_optimizer_state = None
    protocol = None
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
        adam_stage_metrics = evaluate_metrics(
            x_val=x_val,
            xt_ic=xt_ic,
            xt_bc=xt_bc,
            xy_ref=xy_ref,
            ref_times=ref_times,
            ref_values=ref_values,
        )
    else:
        adam_wall_s = 0.0

    final_loss = None
    lm_wall_s = 0.0
    if OPT_SCHEDULE in {"lm", "adam_lm"} and LM_EPOCHS > 0:
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy="direct_solve",
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, [heat_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME}] {epoch:5d}  chi2 = {final_loss:.3e}")
            if optim.state["halt"]:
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
        adam_continue_metrics = evaluate_metrics(
            x_val=x_val,
            xt_ic=xt_ic,
            xt_bc=xt_bc,
            xy_ref=xy_ref,
            ref_times=ref_times,
            ref_values=ref_values,
        )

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
        optim = Predictive_LM_Optimizer(params, [heat_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    wall_s = time.perf_counter() - t0
    final_metrics = evaluate_metrics(
        x_val=x_val,
        xt_ic=xt_ic,
        xt_bc=xt_bc,
        xy_ref=xy_ref,
        ref_times=ref_times,
        ref_values=ref_values,
    )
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
        "fidelity": "official_heat2d_multiscale",
        "device": str(device),
        "seed": env_int("PINNACLE_HEAT2D_MS_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "alpha_x": ALPHA_X,
            "alpha_y": ALPHA_Y,
            "t_max": T_MAX,
            "init_freq_x": INIT_FREQ_X,
            "init_freq_y": INIT_FREQ_Y,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "optimizer_schedule": OPT_SCHEDULE,
            "adam_epochs": ADAM_EPOCHS,
            "adam_compare_epochs": ADAM_COMPARE_EPOCHS,
            "adam_lr": ADAM_LR,
            "adam_weight_decay": ADAM_WEIGHT_DECAY,
            "lm_epochs": LM_EPOCHS,
            "official_ref": REF_FILENAME,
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
        "official_repo": official_repo_status(),
    }
    if protocol is not None:
        payload["protocol"] = protocol
    summary_path = write_summary(SUMMARY_PATH, payload)
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage validation L2RE = {adam_stage_metrics['validation_l2re']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue validation L2RE = {adam_continue_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] validation L2RE = {final_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] mean snapshot L2RE = {final_metrics['mean_l2re_snapshots']:.3e}")
    print(f"[{CASE_NAME}] early-time RMSE = {final_metrics['early_time_rmse']:.3e}")
    print(f"[{CASE_NAME}] final-time RMSE = {final_metrics['final_time_rmse']:.3e}")
    print(f"[{CASE_NAME}] ic RMSE = {final_metrics['ic_rmse']:.3e}")
    print(f"[{CASE_NAME}] bc RMSE = {final_metrics['bc_rmse']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            xt0 = grid_slice(0.0)
            xt1 = grid_slice(T_MAX)
            u0_true = exact_solution(xt0).reshape(GRID_N, GRID_N)
            u0_pred = seg_adapt.forward(xt0).reshape(GRID_N, GRID_N)
            u1_true = exact_solution(xt1).reshape(GRID_N, GRID_N)
            u1_pred = seg_adapt.forward(xt1).reshape(GRID_N, GRID_N)

        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        panels = [
            (u0_true.T, "Exact t=0.00"),
            (u0_pred.T, "Model t=0.00"),
            ((u0_pred - u0_true).abs().T, "|Error| t=0.00"),
            (u1_true.T, f"Exact t={T_MAX:.2f}"),
            (u1_pred.T, f"Model t={T_MAX:.2f}"),
            ((u1_pred - u1_true).abs().T, f"|Error| t={T_MAX:.2f}"),
        ]
        for ax, (data, title) in zip(axes.reshape(-1), panels):
            im = ax.imshow(
                data.detach().cpu().numpy(),
                origin="lower",
                extent=[0.0, 1.0, 0.0, 1.0],
            )
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "heat2d_ms_slices.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
