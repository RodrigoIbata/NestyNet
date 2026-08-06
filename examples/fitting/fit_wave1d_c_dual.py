# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)


EXAMPLE_DIR = Path(__file__).resolve().parent
ROOT = EXAMPLE_DIR.parents[1]


# Run configuration
EPOCHS_LM = 1000
DEFAULT_FILEPATH = str(ROOT / "data" / "wave1d_c_supervised.csv")
BATCH_SIZE = 4096
NDATA_SELECT = BATCH_SIZE
NDATA_SELECT_VAL = BATCH_SIZE
MODEL_BASE_NAME = "G_Model"
BLOCK_SIZE_TARGET = None
SHUFFLE_PARAMETERS = False
GMODEL_SCALE = 0.1
NUM_SEGMENTS = 32
MID_DIM = 4
GRID_NX = 257
GRID_NT = 257
EVAL_BATCH_SIZE = 8192
TARGET_VAL_MSE = 1.0e-6
SUMMARY_PATH = EXAMPLE_DIR / "fit_wave1d_c_dual_summary.json"

# Exact case parameters match examples/PINNacle/wave1d_c.py
WAVE_SPEED = 2.0
MODE_A = 4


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


def mean_loader_mse(model: torch.nn.Module, loader, device: torch.device) -> float:
    total_sq = 0.0
    total_n = 0
    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device=device, dtype=dtype)
            y_batch = y_batch.to(device=device, dtype=dtype)
            pred = model(x_batch)
            err = pred - y_batch
            total_sq += float(err.square().sum().item())
            total_n += int(err.numel())
    return total_sq / max(total_n, 1)


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = float(target.square().sum().sqrt().item())
    if denom <= 0.0:
        return 0.0
    return float((pred - target).square().sum().sqrt().item() / denom)


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).square().mean().sqrt().item())


def build_grid(device: torch.device) -> torch.Tensor:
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
    pred = _batched_cat(grid, lambda xb: model.forward(xb))
    grad_grid = _batched_cat(grid, lambda xb: model.grad(xb))
    hess_grid = _batched_cat(grid, lambda xb: model.grad_grad(xb))
    target = exact_solution(grid)
    grad_target = exact_grad(grid)
    hess_target = exact_hessian_diag(grid)

    u_x = grad_grid[:, 0, 0:1]
    u_t = grad_grid[:, 0, 1:2]
    u_xx = hess_grid[:, 0, 0, 0:1]
    u_tt = hess_grid[:, 0, 1, 1:2]
    pde_residual = u_tt - (WAVE_SPEED ** 2) * u_xx

    return {
        "grid_rel_l2": relative_l2(pred, target),
        "grid_rmse": rmse(pred, target),
        "grid_max_abs": float(torch.max(torch.abs(pred - target)).item()),
        "grid_du_dx_rmse": rmse(u_x, grad_target[:, 0:1]),
        "grid_du_dt_rmse": rmse(u_t, grad_target[:, 1:2]),
        "grid_du_dxx_rmse": rmse(u_xx, hess_target[:, 0, 0, 0:1]),
        "grid_du_dtt_rmse": rmse(u_tt, hess_target[:, 0, 1, 1:2]),
        "pde_rmse": rmse(pde_residual, torch.zeros_like(pde_residual)),
        "pde_max_abs": float(torch.max(torch.abs(pde_residual)).item()),
    }


def setup(cfg=None, filepath: str | None = None):
    if filepath is None:
        filepath = DEFAULT_FILEPATH

    x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    nyvars = y_data.shape[1]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")
    print(f"Dataset: {filepath}")
    print(f"Inputs: {nxvars}, outputs: {nyvars}")

    model1 = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        MID_DIM,
        nxvars,
        NUM_SEGMENTS,
        GMODEL_SCALE,
        dtype,
        device,
        seg_width=1,
    ).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        nyvars,
        MID_DIM,
        NUM_SEGMENTS,
        GMODEL_SCALE,
        dtype,
        device,
    ).to(device).to(dtype)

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

    datagen_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )
    datagen_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )

    print("Size of datasets: training:", len(dataset_train), "validation:", len(dataset_val))

    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(NUM_SEGMENTS),
        block_size_target=None,
        shuffle_parameters=SHUFFLE_PARAMETERS,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(NUM_SEGMENTS),
        block_size_target=BLOCK_SIZE_TARGET,
        shuffle_parameters=SHUFFLE_PARAMETERS,
    )
    model = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    params = list(model.parameters())

    def seg_factory(dataloader):
        adaptor = [model]

        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=adaptor,
                dataloader=dataloader,
                device=device,
            )

        return factory

    residual_module_factories = [seg_factory(datagen_train)]
    residual_module_factories_val = [seg_factory(datagen_val)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            max_iter=EPOCHS_LM,
            iter_info=10,
            chisq_tol=1.0e-14,
        )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg,
    )
    return lm_optimizer, model, datagen_train, datagen_val, device


def main() -> int:
    t0 = time.perf_counter()
    lm_optimizer, model, train_loader, val_loader, device = setup()

    training_losses = []
    validation_losses = []
    best_val_mse = float("inf")
    best_epoch = -1

    for epoch in range(EPOCHS_LM + 1):
        loss, loss_val = lm_optimizer.step()
        loss_f = float(loss)
        loss_val_f = None if loss_val is None else float(loss_val)
        training_losses.append(loss_f)
        validation_losses.append(loss_val_f)

        train_mse = mean_loader_mse(model, train_loader, device)
        val_mse = mean_loader_mse(model, val_loader, device)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch

        if epoch % 10 == 0:
            print(
                f"[Wave1d-C dual] epoch={epoch:4d} "
                f"chi2={loss_f:.6e} train_mse={train_mse:.6e} val_mse={val_mse:.6e}"
            )

        if lm_optimizer.state["halt"]:
            print(f"Training halted at epoch {epoch}")
            break

    grid = build_grid(device)
    derivative_metrics = evaluate_derivative_metrics(model, grid)
    final_train_mse = mean_loader_mse(model, train_loader, device)
    final_val_mse = mean_loader_mse(model, val_loader, device)
    wall_s = time.perf_counter() - t0

    summary = {
        "case_name": "Wave1d-C-dual-supervised",
        "dataset": DEFAULT_FILEPATH,
        "device": str(device),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "config": {
            "epochs_lm": EPOCHS_LM,
            "batch_size": BATCH_SIZE,
            "ndata_select": NDATA_SELECT,
            "ndata_select_val": NDATA_SELECT_VAL,
            "model_base_name": MODEL_BASE_NAME,
            "num_segments": NUM_SEGMENTS,
            "mid_dim": MID_DIM,
            "gmodel_scale": GMODEL_SCALE,
            "target_val_mse": TARGET_VAL_MSE,
        },
        "metrics": {
            "final_train_mse": final_train_mse,
            "final_val_mse": final_val_mse,
            "best_val_mse": best_val_mse,
            "best_val_epoch": best_epoch,
            **derivative_metrics,
            "passes_target": bool(best_val_mse <= TARGET_VAL_MSE),
            "wall_s": wall_s,
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f"[Wave1d-C dual] final train MSE = {final_train_mse:.6e}")
    print(f"[Wave1d-C dual] final val   MSE = {final_val_mse:.6e}")
    print(f"[Wave1d-C dual] best  val   MSE = {best_val_mse:.6e} at epoch {best_epoch}")
    print(f"[Wave1d-C dual] grid rel L2 = {derivative_metrics['grid_rel_l2']:.6e}")
    print(f"[Wave1d-C dual] grid RMSE   = {derivative_metrics['grid_rmse']:.6e}")
    print(f"[Wave1d-C dual] du/dx RMSE  = {derivative_metrics['grid_du_dx_rmse']:.6e}")
    print(f"[Wave1d-C dual] du/dt RMSE  = {derivative_metrics['grid_du_dt_rmse']:.6e}")
    print(f"[Wave1d-C dual] dxx  RMSE   = {derivative_metrics['grid_du_dxx_rmse']:.6e}")
    print(f"[Wave1d-C dual] dtt  RMSE   = {derivative_metrics['grid_du_dtt_rmse']:.6e}")
    print(f"[Wave1d-C dual] PDE  RMSE   = {derivative_metrics['pde_rmse']:.6e}")
    print(f"[Wave1d-C dual] target met  = {best_val_mse <= TARGET_VAL_MSE}")
    print(f"[Wave1d-C dual] summary     = {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
