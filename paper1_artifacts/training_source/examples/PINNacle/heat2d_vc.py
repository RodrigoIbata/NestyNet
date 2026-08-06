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
from official_assets import (
    load_official_comsol_grid_table,
    load_official_ref_array,
    official_repo_status,
)

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Heat2d-VC"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_HEAT2D_VC_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_HEAT2D_VC_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_HEAT2D_VC_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_HEAT2D_VC_MODEL_SCALE", 0.1)
T_MAX = env_float("PINNACLE_HEAT2D_VC_T_MAX", 5.0)
FORCING_A = env_float("PINNACLE_HEAT2D_VC_FORCING_A", 200.0)
FORCING_MX = env_int("PINNACLE_HEAT2D_VC_FORCING_MX", 1)
FORCING_MY = env_int("PINNACLE_HEAT2D_VC_FORCING_MY", 5)
FORCING_MT = env_int("PINNACLE_HEAT2D_VC_FORCING_MT", 1)
N_COLLOCATION = env_int("PINNACLE_HEAT2D_VC_COLL", 4096)
N_BC = env_int("PINNACLE_HEAT2D_VC_N_BC", 768)
N_IC = env_int("PINNACLE_HEAT2D_VC_N_IC", 768)
PDE_WEIGHT = env_float("PINNACLE_HEAT2D_VC_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_HEAT2D_VC_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_HEAT2D_VC_IC_WEIGHT", 20.0)
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_HEAT2D_VC_OPT_SCHEDULE",
    os.environ.get("PINNACLE_HEAT2D_VC_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
MODEL_FAMILY = os.environ.get("PINNACLE_HEAT2D_VC_MODEL_FAMILY", "single").strip().lower()
if MODEL_FAMILY not in {"single", "dual"}:
    raise ValueError(
        "Unsupported PINNACLE_HEAT2D_VC_MODEL_FAMILY="
        f"{MODEL_FAMILY!r}; expected 'single' or 'dual'."
    )
DUAL_MID_DIM = env_int("PINNACLE_HEAT2D_VC_DUAL_MID_DIM", 5)
DUAL_STAGE0_NUM_SEGMENTS = env_int("PINNACLE_HEAT2D_VC_DUAL_STAGE0_NUM_SEGMENTS", NUM_SEGMENTS)
DUAL_STAGE1_NUM_SEGMENTS = env_int("PINNACLE_HEAT2D_VC_DUAL_STAGE1_NUM_SEGMENTS", NUM_SEGMENTS)
DUAL_STAGE0_SEG_WIDTH = env_int("PINNACLE_HEAT2D_VC_DUAL_STAGE0_SEG_WIDTH", 1)
DUAL_STAGE1_SEG_WIDTH = env_int("PINNACLE_HEAT2D_VC_DUAL_STAGE1_SEG_WIDTH", 1)
LM_EPOCHS = env_int("PINNACLE_HEAT2D_VC_LM_EPOCHS", env_int("PINNACLE_HEAT2D_VC_EPOCHS", 400))
ADAM_EPOCHS = env_int("PINNACLE_HEAT2D_VC_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_HEAT2D_VC_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_HEAT2D_VC_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_HEAT2D_VC_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_HEAT2D_VC_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_HEAT2D_VC_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_HEAT2D_VC_N_VAL", 4096)
GRID_N = env_int("PINNACLE_HEAT2D_VC_GRID_N", 128)
SUMMARY_PATH = EXAMPLE_DIR / "heat2d_vc_summary.json"
REF_FILENAME = "heat_darcy.dat"
COEF_FILENAME = "heat_2d_coef_256.dat"


def _load_coefficient_grid() -> torch.Tensor:
    raw = load_official_ref_array(COEF_FILENAME)
    n_total = int(raw.shape[0])
    side = int(round(math.sqrt(n_total)))
    if side * side != n_total:
        raise ValueError(f"Unexpected coefficient table shape {raw.shape} for {COEF_FILENAME}")
    values = raw[:, 2].reshape(side, side)
    return torch.as_tensor(values, device=device, dtype=dtype)


COEFFICIENT_GRID = _load_coefficient_grid()
COEFFICIENT_RES = int(COEFFICIENT_GRID.size(0))


def diffusion_coeff(xt: torch.Tensor) -> torch.Tensor:
    xy = xt[:, :2]
    scale = float(COEFFICIENT_RES - 1)
    ix = torch.clamp((xy[:, 0] * scale).round().long(), 0, COEFFICIENT_RES - 1)
    iy = torch.clamp((xy[:, 1] * scale).round().long(), 0, COEFFICIENT_RES - 1)
    return COEFFICIENT_GRID[iy, ix].unsqueeze(1)


def source_term(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    y = xt[:, 1:2]
    t = xt[:, 2:3]
    return (
        FORCING_A
        * torch.sin(float(FORCING_MX) * math.pi * x)
        * torch.sin(float(FORCING_MY) * math.pi * y)
        * torch.sin(float(FORCING_MT) * math.pi * t)
    )


def initial_condition(x_ic: torch.Tensor) -> torch.Tensor:
    return torch.zeros(x_ic.size(0), 1, device=x_ic.device, dtype=x_ic.dtype)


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


def _optional_seg_width(value: int) -> int | None:
    return None if int(value) <= 0 else int(value)


def build_kernel() -> torch.nn.Module:
    if MODEL_FAMILY == "single":
        base_model = nestynet.nets.NestyNet_Model(
            "G_Model",
            1,
            3,
            NUM_SEGMENTS,
            MODEL_SCALE,
            dtype,
            device,
        ).to(device).to(dtype)
        return nestynet.adaptors.SegmentedAdaptor(
            base_model,
            segments=torch.arange(NUM_SEGMENTS, device=device),
        ).to(device).to(dtype)

    stage0_model = nestynet.nets.NestyNet_Model(
        "G_Model",
        DUAL_MID_DIM,
        3,
        DUAL_STAGE0_NUM_SEGMENTS,
        MODEL_SCALE,
        dtype,
        device,
        seg_width=_optional_seg_width(DUAL_STAGE0_SEG_WIDTH),
    ).to(device).to(dtype)
    stage1_model = nestynet.nets.NestyNet_Model(
        "G_Model",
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


class Heat2DVCProvider(nestynet.adaptors.TimePDESegmentedAdaptor):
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
        grad = self.Kern.grad(x)
        H = self.Kern.grad_grad(x)
        a = diffusion_coeff(x)
        u_t = grad[:, :, 2]
        lap = H[:, :, 0, 0] + H[:, :, 1, 1]
        return u_t - a * lap - source_term(x)

    def ic_target(self, x_ic):
        return initial_condition(x_ic)

    def bc_target(self, x_bc):
        return torch.zeros(x_bc.size(0), 1, device=x_bc.device, dtype=x_bc.dtype)

    def diag(self, cache, out_dim=None, **kw):
        return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        return self._dense_by_jvp(cache, out_dim)


def heat_factory(_optim):
    provider = Heat2DVCProvider(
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
        grad_val = model.grad(x_val)
        H_val = model.grad_grad(x_val)
        a_val = diffusion_coeff(x_val)
        r_val = grad_val[:, :, 2] - a_val * (H_val[:, :, 0, 0] + H_val[:, :, 1, 1]) - source_term(x_val)
        res_stats = residual_summary(r_val)

        ic_rmse = rmse(seg_adapt.forward(xt_ic), initial_condition(xt_ic))
        bc_rmse = rmse(seg_adapt.forward(xt_bc), torch.zeros(xt_bc.size(0), 1, device=device, dtype=dtype))

        l2re_by_time: dict[str, float] = {}
        rmse_by_time: dict[str, float] = {}
        sum_sq_err = 0.0
        sum_sq_true = 0.0
        final_time_rmse = float("nan")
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
            l2re_by_time[f"{t_snap:.2f}"] = relative_l2_error(pred, true)
            rmse_by_time[f"{t_snap:.2f}"] = rmse(pred, true)
            sum_sq_err += float((err * err).sum().item())
            sum_sq_true += float((true * true).sum().item())
            if idx == len(ref_times) - 1:
                final_time_rmse = rmse(pred, true)

        val_l2re = math.sqrt(sum_sq_err / max(sum_sq_true, 1e-30))
        val_rmse = math.sqrt(sum_sq_err / max(ref_values.numel(), 1))
        mean_l2re_snapshots = float(np.mean(list(l2re_by_time.values()))) if l2re_by_time else float("nan")

    return {
        "validation_l2re": val_l2re,
        "validation_rmse": val_rmse,
        "mean_l2re_snapshots": mean_l2re_snapshots,
        "ic_rmse": ic_rmse,
        "bc_rmse": bc_rmse,
        "final_time_rmse": final_time_rmse,
        "l2re_by_time": l2re_by_time,
        "rmse_by_time": rmse_by_time,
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
        "fidelity": "official_heat2d_varying_coef",
        "device": str(device),
        "seed": env_int("PINNACLE_HEAT2D_VC_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "model_family": MODEL_FAMILY,
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "t_max": T_MAX,
            "forcing_a": FORCING_A,
            "forcing_modes": [FORCING_MX, FORCING_MY, FORCING_MT],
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
            "official_coefficient_file": COEF_FILENAME,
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
    if MODEL_FAMILY == "dual":
        payload["config"]["dual"] = {
            "mid_dim": DUAL_MID_DIM,
            "stage0_num_segments": DUAL_STAGE0_NUM_SEGMENTS,
            "stage1_num_segments": DUAL_STAGE1_NUM_SEGMENTS,
            "stage0_seg_width": _optional_seg_width(DUAL_STAGE0_SEG_WIDTH),
            "stage1_seg_width": _optional_seg_width(DUAL_STAGE1_SEG_WIDTH),
        }
    summary_path = write_summary(SUMMARY_PATH, payload)
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage validation L2RE = {adam_stage_metrics['validation_l2re']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue validation L2RE = {adam_continue_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] validation L2RE = {final_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] final-time RMSE = {final_metrics['final_time_rmse']:.3e}")
    print(f"[{CASE_NAME}] ic RMSE = {final_metrics['ic_rmse']:.3e}")
    print(f"[{CASE_NAME}] bc RMSE = {final_metrics['bc_rmse']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            xt_plot = grid_slice(T_MAX)
            u_plot_pred = seg_adapt.forward(xt_plot).reshape(GRID_N, GRID_N)
            coeff_plot = diffusion_coeff(xt_plot).reshape(GRID_N, GRID_N)
            ref_xy, ref_times, ref_values = load_reference_table(device=device, dtype=dtype)
            t_final = ref_times[-1]
            final_values = ref_values[:, -1]
            x_ref = ref_xy[:, 0]
            y_ref = ref_xy[:, 1]
            ix = torch.clamp((x_ref * float(GRID_N - 1)).round().long(), 0, GRID_N - 1)
            iy = torch.clamp((y_ref * float(GRID_N - 1)).round().long(), 0, GRID_N - 1)
            u_plot_true = torch.zeros(GRID_N, GRID_N, device=device, dtype=dtype)
            counts = torch.zeros(GRID_N, GRID_N, device=device, dtype=dtype)
            u_plot_true.index_put_((ix, iy), final_values, accumulate=True)
            counts.index_put_((ix, iy), torch.ones_like(final_values), accumulate=True)
            u_plot_true = u_plot_true / counts.clamp_min(1.0)

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, data, title in zip(
            axes,
            [coeff_plot.T, u_plot_true.T, u_plot_pred.T],
            ["Diffusion coeff", f"Reference t={t_final:.2f}", f"Model t={T_MAX:.2f}"],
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
        out_path = EXAMPLE_DIR / "heat2d_vc_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
