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
torch.set_default_dtype(dtype)


EXAMPLE_DIR = Path(__file__).resolve().parent
ROOT = EXAMPLE_DIR.parents[1]


# Run configuration
EPOCHS_ADAM = 5000
LR = 1.0e-3
WEIGHT_DECAY = 0.0
PRINT_EVERY = 250
DEFAULT_FILEPATH = str(ROOT / "data" / "wave1d_c_supervised.csv")
BATCH_SIZE = 4096
NDATA_SELECT = BATCH_SIZE
NDATA_SELECT_VAL = BATCH_SIZE
WIDTH = 100
DEPTH = 5
GRID_NX = 257
GRID_NT = 257
EVAL_BATCH_SIZE = 4096
TARGET_VAL_MSE = 1.0e-6
SUMMARY_PATH = EXAMPLE_DIR / "fit_wave1d_c_mlp_summary.json"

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


class TanhMLP(torch.nn.Module):
    def __init__(self, input_dim: int = 2, width: int = WIDTH, depth: int = DEPTH, output_dim: int = 1):
        super().__init__()
        layers: list[torch.nn.Module] = []
        in_dim = int(input_dim)
        for _ in range(int(depth)):
            layers.append(torch.nn.Linear(in_dim, int(width), dtype=dtype))
            layers.append(torch.nn.Tanh())
            in_dim = int(width)
        layers.append(torch.nn.Linear(in_dim, int(output_dim), dtype=dtype))
        self.net = torch.nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.net:
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_normal_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_derivative_metrics(model: torch.nn.Module, grid: torch.Tensor) -> dict[str, float]:
    pred = _batched_cat(grid, lambda xb: model(xb))
    grad_parts = []
    hess_parts = []
    for start in range(0, grid.shape[0], EVAL_BATCH_SIZE):
        stop = min(start + EVAL_BATCH_SIZE, grid.shape[0])
        xb = grid[start:stop].clone().detach().requires_grad_(True)
        yb = model(xb)
        grad = torch.autograd.grad(yb.sum(), xb, create_graph=True)[0]
        u_xx = torch.autograd.grad(grad[:, 0].sum(), xb, create_graph=True)[0][:, 0:1]
        u_tt = torch.autograd.grad(grad[:, 1].sum(), xb, create_graph=False)[0][:, 1:2]
        g = torch.zeros(xb.shape[0], 1, 2, device=xb.device, dtype=xb.dtype)
        h = torch.zeros(xb.shape[0], 1, 2, 2, device=xb.device, dtype=xb.dtype)
        g[:, 0, 0] = grad[:, 0]
        g[:, 0, 1] = grad[:, 1]
        h[:, 0, 0, 0] = u_xx[:, 0]
        h[:, 0, 1, 1] = u_tt[:, 0]
        grad_parts.append(g.detach())
        hess_parts.append(h.detach())
    grad_grid = torch.cat(grad_parts, dim=0)
    hess_grid = torch.cat(hess_parts, dim=0)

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


def setup(filepath: str | None = None):
    if filepath is None:
        filepath = DEFAULT_FILEPATH

    x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    nyvars = y_data.shape[1]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")
    print(f"Dataset: {filepath}")
    print(f"Inputs: {nxvars}, outputs: {nyvars}")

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
        dataset_train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )
    datagen_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )

    print("Size of datasets: training:", len(dataset_train), "validation:", len(dataset_val))
    model = TanhMLP(input_dim=nxvars, output_dim=nyvars).to(device).to(dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.MSELoss(reduction="mean")
    return model, optimizer, criterion, datagen_train, datagen_val, device


def main() -> int:
    t0 = time.perf_counter()
    model, optimizer, criterion, train_loader, val_loader, device = setup()

    train_history = []
    val_history = []
    best_val_mse = float("inf")
    best_epoch = -1

    for epoch in range(EPOCHS_ADAM + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device=device, dtype=dtype)
            y_batch = y_batch.to(device=device, dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()

        train_mse = mean_loader_mse(model, train_loader, device)
        val_mse = mean_loader_mse(model, val_loader, device)
        train_history.append(train_mse)
        val_history.append(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch

        if epoch % PRINT_EVERY == 0:
            print(
                f"[Wave1d-C mlp] epoch={epoch:4d} "
                f"train_mse={train_mse:.6e} val_mse={val_mse:.6e}"
            )

    grid = build_grid(device)
    derivative_metrics = evaluate_derivative_metrics(model, grid)
    final_train_mse = train_history[-1]
    final_val_mse = val_history[-1]
    wall_s = time.perf_counter() - t0

    summary = {
        "case_name": "Wave1d-C-mlp-supervised",
        "dataset": DEFAULT_FILEPATH,
        "device": str(device),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "config": {
            "epochs_adam": EPOCHS_ADAM,
            "batch_size": BATCH_SIZE,
            "ndata_select": NDATA_SELECT,
            "ndata_select_val": NDATA_SELECT_VAL,
            "width": WIDTH,
            "depth": DEPTH,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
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

    print(f"[Wave1d-C mlp] final train MSE = {final_train_mse:.6e}")
    print(f"[Wave1d-C mlp] final val   MSE = {final_val_mse:.6e}")
    print(f"[Wave1d-C mlp] best  val   MSE = {best_val_mse:.6e} at epoch {best_epoch}")
    print(f"[Wave1d-C mlp] grid rel L2 = {derivative_metrics['grid_rel_l2']:.6e}")
    print(f"[Wave1d-C mlp] grid RMSE   = {derivative_metrics['grid_rmse']:.6e}")
    print(f"[Wave1d-C mlp] du/dx RMSE  = {derivative_metrics['grid_du_dx_rmse']:.6e}")
    print(f"[Wave1d-C mlp] du/dt RMSE  = {derivative_metrics['grid_du_dt_rmse']:.6e}")
    print(f"[Wave1d-C mlp] dxx  RMSE   = {derivative_metrics['grid_du_dxx_rmse']:.6e}")
    print(f"[Wave1d-C mlp] dtt  RMSE   = {derivative_metrics['grid_du_dtt_rmse']:.6e}")
    print(f"[Wave1d-C mlp] PDE  RMSE   = {derivative_metrics['pde_rmse']:.6e}")
    print(f"[Wave1d-C mlp] target met  = {best_val_mse <= TARGET_VAL_MSE}")
    print(f"[Wave1d-C mlp] summary     = {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
