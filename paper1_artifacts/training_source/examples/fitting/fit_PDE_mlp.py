# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Supervised 5x100 tanh MLP fit for the PINNacle Wave1D target,
followed by the same PDE/BC/IC/velocity-IC audit as fit_PDE.py.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
torch.set_default_dtype(dtype)


EPOCHS_ADAM = 5000
LR = 1.0e-3
WEIGHT_DECAY = 0.0
PRINT_EVERY = 500

default_filepath = "data/my_dataset.csv"
batch_size = 2000
ndata_select = batch_size * 1
ndata_select_val = batch_size * 1

WIDTH = 100
DEPTH = 5

WAVE_SPEED = 2.0
MODE_A = 4
PDE_WEIGHT = 1.0
BC_WEIGHT = 20.0
IC_WEIGHT = 20.0
IV_WEIGHT = 20.0

GRID_NX = 161
GRID_NT = 161
EVAL_BATCH_SIZE = 2048
SUMMARY_PATH = Path(__file__).resolve().with_name("fit_PDE_mlp_summary.json")


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    return (
        torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        + 0.5 * torch.sin(float(MODE_A) * math.pi * x) * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )


def initial_displacement(x_ic: torch.Tensor) -> torch.Tensor:
    x = x_ic[:, 0:1]
    return torch.sin(math.pi * x) + 0.5 * torch.sin(float(MODE_A) * math.pi * x)


def initial_velocity(x_iv: torch.Tensor) -> torch.Tensor:
    return torch.zeros(x_iv.shape[0], 1, device=x_iv.device, dtype=x_iv.dtype)


def _exact_grad(xt: torch.Tensor) -> torch.Tensor:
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


def _exact_hessian_diag(xt: torch.Tensor) -> torch.Tensor:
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
    out = torch.zeros(xt.shape[0], 1, 2, 2, device=xt.device, dtype=xt.dtype)
    out[:, 0, 0, 0] = u_xx[:, 0]
    out[:, 0, 1, 1] = u_tt[:, 0]
    return out


def mean_square(t: torch.Tensor) -> float:
    return float(torch.mean(torch.square(t)).item())


def rmse(t: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(torch.square(t))).item())


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = torch.linalg.norm(target).item()
    if denom == 0.0:
        return float("inf")
    return float(torch.linalg.norm(pred - target).item() / denom)


def _batched_cat(x: torch.Tensor, fn):
    parts = []
    for start in range(0, x.shape[0], EVAL_BATCH_SIZE):
        stop = min(start + EVAL_BATCH_SIZE, x.shape[0])
        parts.append(fn(x[start:stop]))
    return torch.cat(parts, dim=0)


def build_regular_grid(nx: int, nt: int, *, device: torch.device) -> torch.Tensor:
    xs = torch.linspace(0.0, 1.0, int(nx), device=device, dtype=dtype)
    ts = torch.linspace(0.0, 1.0, int(nt), device=device, dtype=dtype)
    xx, tt = torch.meshgrid(xs, ts, indexing="ij")
    return torch.stack([xx.reshape(-1), tt.reshape(-1)], dim=1)


def boundary_grid(nt: int, *, device: torch.device) -> torch.Tensor:
    ts = torch.linspace(0.0, 1.0, int(nt), device=device, dtype=dtype)
    left = torch.stack([torch.zeros_like(ts), ts], dim=1)
    right = torch.stack([torch.ones_like(ts), ts], dim=1)
    return torch.cat([left, right], dim=0)


def initial_grid(nx: int, *, device: torch.device) -> torch.Tensor:
    xs = torch.linspace(0.0, 1.0, int(nx), device=device, dtype=dtype)
    return torch.stack([xs, torch.zeros_like(xs)], dim=1)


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


def derivative_consistency_probe(model: torch.nn.Module, *, device: torch.device) -> dict[str, float]:
    probe = build_regular_grid(17, 17, device=device)[::5].clone().detach().requires_grad_(True)
    pred = model(probe)
    grad = torch.autograd.grad(pred.sum(), probe, create_graph=True)[0]
    u_xx = torch.autograd.grad(grad[:, 0].sum(), probe, create_graph=True)[0][:, 0:1]
    u_tt = torch.autograd.grad(grad[:, 1].sum(), probe, create_graph=False)[0][:, 1:2]
    return {
        "grad_x_rmse": rmse(grad[:, 0:1] - _exact_grad(probe.detach())[:, 0:1]),
        "grad_t_rmse": rmse(grad[:, 1:2] - _exact_grad(probe.detach())[:, 1:2]),
        "hess_xx_rmse": rmse(u_xx - _exact_hessian_diag(probe.detach())[:, 0, 0, 0:1]),
        "hess_tt_rmse": rmse(u_tt - _exact_hessian_diag(probe.detach())[:, 0, 1, 1:2]),
    }


def evaluate_grid_values(model: torch.nn.Module, xt: torch.Tensor) -> torch.Tensor:
    return _batched_cat(xt, lambda xb: model(xb))


def evaluate_grid_grad_hess(model: torch.nn.Module, xt: torch.Tensor):
    grad_parts = []
    hess_parts = []
    for start in range(0, xt.shape[0], EVAL_BATCH_SIZE):
        stop = min(start + EVAL_BATCH_SIZE, xt.shape[0])
        xb = xt[start:stop].clone().detach().requires_grad_(True)
        pred = model(xb)
        grad = torch.autograd.grad(pred.sum(), xb, create_graph=True)[0]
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
    return torch.cat(grad_parts, dim=0), torch.cat(hess_parts, dim=0)


def audit_wave_constraints(model: torch.nn.Module, *, device: torch.device) -> dict[str, float]:
    xt_grid = build_regular_grid(GRID_NX, GRID_NT, device=device)
    y_true = exact_solution(xt_grid)
    y_pred = evaluate_grid_values(model, xt_grid)

    grad_grid, hess_grid = evaluate_grid_grad_hess(model, xt_grid)
    exact_grad = _batched_cat(xt_grid, lambda xb: _exact_grad(xb))
    exact_hess = _batched_cat(xt_grid, lambda xb: _exact_hessian_diag(xb))

    u_x = grad_grid[:, 0, 0:1]
    u_t = grad_grid[:, 0, 1:2]
    u_xx = hess_grid[:, 0, 0, 0:1]
    u_tt = hess_grid[:, 0, 1, 1:2]
    pde_residual = u_tt - (WAVE_SPEED ** 2) * u_xx

    x_bc = boundary_grid(GRID_NT, device=device)
    bc_pred = evaluate_grid_values(model, x_bc)
    bc_residual = bc_pred - exact_solution(x_bc)

    x_ic = initial_grid(GRID_NX, device=device)
    ic_pred = evaluate_grid_values(model, x_ic)
    ic_residual = ic_pred - initial_displacement(x_ic)

    grad_ic, _ = evaluate_grid_grad_hess(model, x_ic)
    iv_residual = grad_ic[:, 0, 1:2] - initial_velocity(x_ic)

    weighted_mean_square = (
        PDE_WEIGHT * mean_square(pde_residual)
        + BC_WEIGHT * mean_square(bc_residual)
        + IC_WEIGHT * mean_square(ic_residual)
        + IV_WEIGHT * mean_square(iv_residual)
    )

    return {
        "grid_rel_l2": relative_l2(y_pred, y_true),
        "grid_rmse": rmse(y_pred - y_true),
        "grid_max_abs": float(torch.max(torch.abs(y_pred - y_true)).item()),
        "grid_du_dx_rmse": rmse(u_x - exact_grad[:, 0:1]),
        "grid_du_dt_rmse": rmse(u_t - exact_grad[:, 1:2]),
        "grid_du_dxx_rmse": rmse(u_xx - exact_hess[:, 0, 0, 0:1]),
        "grid_du_dtt_rmse": rmse(u_tt - exact_hess[:, 0, 1, 1:2]),
        "pde_mse": mean_square(pde_residual),
        "pde_rmse": rmse(pde_residual),
        "pde_max_abs": float(torch.max(torch.abs(pde_residual)).item()),
        "bc_mse": mean_square(bc_residual),
        "ic_mse": mean_square(ic_residual),
        "iv_mse": mean_square(iv_residual),
        "weighted_constraint_mse": weighted_mean_square,
        "derivative_consistency_probe": derivative_consistency_probe(model, device=device),
    }


if __name__ == "__main__":
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(default_filepath)
    print("Number of x variables: ", Nxvars)
    Nyvars = y_data.shape[1]
    print("Number of y variables: ", Nyvars)
    print("Number of variables output by non-linear function: ", Nyvars)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")

    dataset_train = nestynet.dataloader.PhysDataset(
        default_filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        default_filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
    datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)
    print("Size of datasets: training: ", len(dataset_train), " validation: ", len(dataset_val))

    model = TanhMLP().to(device).to(dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = torch.nn.MSELoss(reduction="sum")

    train_history: list[float] = []
    val_history: list[float] = []

    for epoch in range(EPOCHS_ADAM + 1):
        model.train()
        running = 0.0
        for batch_data in datagen_train:
            x, y, *_ = batch_data
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
        train_chisq = running / len(datagen_train)
        train_history.append(train_chisq)

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for batch_data in datagen_val:
                x, y, *_ = batch_data
                x = x.to(device)
                y = y.to(device)
                val_running += float(criterion(model(x), y).item())
        val_chisq = val_running / len(datagen_val)
        val_history.append(val_chisq)

        if epoch % PRINT_EVERY == 0:
            print(f"[Adam] {epoch:5d}  train_chisq = {train_chisq:.6e}  val_chisq = {val_chisq:.6e}")

    audit = audit_wave_constraints(model, device=device)
    payload = {
        "filepath": default_filepath,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "epochs_run": len(train_history),
        "final_train_chisq": train_history[-1],
        "final_val_chisq": val_history[-1],
        "audit": audit,
    }

    SUMMARY_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\nWave1D supervised MLP -> PDE audit")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nSummary written to {SUMMARY_PATH}")
