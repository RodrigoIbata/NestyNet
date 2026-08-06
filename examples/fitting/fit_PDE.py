# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Direct-fit then PDE-audit experiment for the PINNacle Wave1D target.

This starts from the same DualSegmentedAdaptor-style supervised fit as
examples/fitting/fit_dual.py, then evaluates the fitted model against the
Wave1D PDE/BC/IC/velocity-IC constraints used in the benchmark.

The goal is diagnostic:
    if the direct-fit model already has tiny PDE/constraint loss,
    then the PINN difficulty is likely reachability / optimization path.
    if not, then the direct-fit solution is not derivative-accurate enough.
"""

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


# region Set up the choices for this run:
Epochs_LM = 1000

default_filepath = "data/my_dataset.csv"
batch_size = 2000
ndata_select = batch_size * 1
ndata_select_val = batch_size * 1

model_base_name = "G_Model"
block_size_target = None
shuffle_parameters = False

Gmodel_scale = 0.1
num_segments = 16*4
mid_dim = 4

WAVE_SPEED = 2.0
MODE_A = 4
PDE_WEIGHT = 1.0
BC_WEIGHT = 20.0
IC_WEIGHT = 20.0
IV_WEIGHT = 20.0

GRID_NX = 161
GRID_NT = 161
EVAL_BATCH_SIZE = 4096
SUMMARY_PATH = Path(__file__).resolve().with_name("fit_PDE_summary.json")
# endregion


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


def setup(cfg=None, filepath=None):
    if filepath is None:
        filepath = default_filepath

    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    print("Number of x variables: ", Nxvars)
    Nyvars = y_data.shape[1]
    print("Number of y variables: ", Nyvars)
    Nout_size = Nyvars
    print("Number of variables output by non-linear function: ", Nout_size)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")

    model1 = nestynet.nets.NestyNet_Model(
        model_base_name,
        mid_dim,
        Nxvars,
        num_segments,
        Gmodel_scale,
        dtype,
        device,
        seg_width=1,
    ).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(
        model_base_name,
        Nyvars,
        mid_dim,
        num_segments,
        Gmodel_scale,
        dtype,
        device,
    ).to(device).to(dtype)

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_train_noshuffle = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_val_noshuffle = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    print("Size of datasets: training: ", len(dataset_train), " validation: ", len(dataset_val))

    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(num_segments),
        block_size_target=None,
        shuffle_parameters=shuffle_parameters,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(num_segments),
        block_size_target=block_size_target,
        shuffle_parameters=shuffle_parameters,
    )

    adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    params = list(adapt.parameters())

    def seg_factory(dataloader):
        adaptor = [adapt]

        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=adaptor,
                dataloader=dataloader,
                device=device,
            )

        return factory

    residual_module_factories = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            iter_info=100,
            chisq_tol=1e-10,
        )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg,
    )

    return {
        "optimizer": lm_optimizer,
        "adapt": adapt,
        "device": device,
        "filepath": filepath,
        "param_count": int(sum(p.numel() for p in adapt.parameters())),
    }


def audit_wave_constraints(adapt, *, device: torch.device) -> dict[str, float]:
    xt_grid = build_regular_grid(GRID_NX, GRID_NT, device=device)
    y_true = exact_solution(xt_grid)
    y_pred = _batched_cat(xt_grid, lambda xb: adapt.forward(xb))

    grad_grid = _batched_cat(xt_grid, lambda xb: adapt.grad(xb))
    hess_grid = _batched_cat(xt_grid, lambda xb: adapt.grad_grad(xb))
    exact_grad = _batched_cat(xt_grid, lambda xb: _exact_grad(xb))
    exact_hess = _batched_cat(xt_grid, lambda xb: _exact_hessian_diag(xb))

    u_x = grad_grid[:, 0, 0:1]
    u_t = grad_grid[:, 0, 1:2]
    u_xx = hess_grid[:, 0, 0, 0:1]
    u_tt = hess_grid[:, 0, 1, 1:2]
    pde_residual = u_tt - (WAVE_SPEED ** 2) * u_xx

    x_bc = boundary_grid(GRID_NT, device=device)
    bc_pred = _batched_cat(x_bc, lambda xb: adapt.forward(xb))
    bc_residual = bc_pred - exact_solution(x_bc)

    x_ic = initial_grid(GRID_NX, device=device)
    ic_pred = _batched_cat(x_ic, lambda xb: adapt.forward(xb))
    ic_residual = ic_pred - initial_displacement(x_ic)

    grad_ic = _batched_cat(x_ic, lambda xb: adapt.grad(xb))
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
        "derivative_consistency_probe": derivative_consistency_probe(adapt, device=device),
    }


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


def derivative_consistency_probe(adapt, *, device: torch.device) -> dict[str, float]:
    probe = build_regular_grid(17, 17, device=device)[::5].clone().detach().requires_grad_(True)
    pred = adapt.forward(probe)
    grad_auto = torch.autograd.grad(pred.sum(), probe, create_graph=True)[0]
    u_xx_auto = torch.autograd.grad(grad_auto[:, 0].sum(), probe, create_graph=True)[0][:, 0:1]
    u_tt_auto = torch.autograd.grad(grad_auto[:, 1].sum(), probe, create_graph=False)[0][:, 1:2]

    grad_analytic = adapt.grad(probe.detach())
    hess_analytic = adapt.grad_grad(probe.detach())

    grad_x_err = grad_analytic[:, 0, 0:1] - grad_auto[:, 0:1].detach()
    grad_t_err = grad_analytic[:, 0, 1:2] - grad_auto[:, 1:2].detach()
    hess_xx_err = hess_analytic[:, 0, 0, 0:1] - u_xx_auto.detach()
    hess_tt_err = hess_analytic[:, 0, 1, 1:2] - u_tt_auto.detach()

    return {
        "grad_x_rmse": rmse(grad_x_err),
        "grad_t_rmse": rmse(grad_t_err),
        "hess_xx_rmse": rmse(hess_xx_err),
        "hess_tt_rmse": rmse(hess_tt_err),
    }


if __name__ == "__main__":
    state = setup()
    lm_optimizer = state["optimizer"]
    adapt = state["adapt"]
    device = state["device"]

    training_losses_LM = []
    validation_losses_LM = []

    for epoch in range(Epochs_LM + 1):
        loss, loss_val = lm_optimizer.step()
        training_losses_LM.append(float(loss))
        validation_losses_LM.append(float(loss_val))

        if lm_optimizer.state["halt"]:
            print(f"Training halted at epoch {epoch + 1}")
            break

    audit = audit_wave_constraints(adapt, device=device)
    payload = {
        "filepath": state["filepath"],
        "param_count": state["param_count"],
        "epochs_run": len(training_losses_LM),
        "final_train_chisq": training_losses_LM[-1],
        "final_val_chisq": validation_losses_LM[-1],
        "audit": audit,
    }

    SUMMARY_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\nWave1D direct-fit -> PDE audit")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nSummary written to {SUMMARY_PATH}")
