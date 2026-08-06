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
from torch.utils.data import DataLoader, TensorDataset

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
from metrics import relative_l2_error, residual_summary, rmse
from official_assets import load_official_ref_array, official_repo_status

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "KS"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_KS_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_KS_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


X_LO = 0.0
X_HI = 2.0 * math.pi
T_LO = 0.0
T_HI = 1.0
X_PERIOD = X_HI - X_LO
REF_FILENAME = "Kuramoto_Sivashinsky.dat"

NUM_SEGMENTS = env_int("PINNACLE_KS_NUM_SEGMENTS", 8)
MODEL_SCALE = env_float("PINNACLE_KS_MODEL_SCALE", 0.1)
ALPHA = env_float("PINNACLE_KS_ALPHA", 100.0 / 16.0)
BETA = env_float("PINNACLE_KS_BETA", 100.0 / (16.0 * 16.0))
GAMMA = env_float("PINNACLE_KS_GAMMA", 100.0 / (16.0**4))
N_COLLOCATION = env_int("PINNACLE_KS_COLL", 768)
N_BC = env_int("PINNACLE_KS_N_BC", 0)
N_IC = env_int("PINNACLE_KS_N_IC", 384)
PDE_WEIGHT = env_float("PINNACLE_KS_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_KS_BC_WEIGHT", 0.0)
IC_WEIGHT = env_float("PINNACLE_KS_IC_WEIGHT", 20.0)
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_KS_OPT_SCHEDULE",
    os.environ.get("PINNACLE_KS_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
LM_EPOCHS = env_int("PINNACLE_KS_LM_EPOCHS", env_int("PINNACLE_KS_EPOCHS", 120))
ADAM_EPOCHS = env_int("PINNACLE_KS_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_KS_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_KS_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_KS_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_KS_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_KS_PRINT_EVERY", 10)
WARMUP_EPOCHS = env_int("PINNACLE_KS_WARMUP_EPOCHS", 40)
WARMUP_POINTS = env_int("PINNACLE_KS_WARMUP_POINTS", 512)
GRID_N = env_int("PINNACLE_KS_GRID_N", 512)
GRID_NT = env_int("PINNACLE_KS_GRID_NT", 251)
SUMMARY_PATH = EXAMPLE_DIR / "kuramoto_sivashinsky_summary.json"


def initial_condition(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    return torch.cos(x) * (1.0 + torch.sin(x))


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.rand(int(n), 1, device=device, dtype=dtype)
    x = float(X_LO) + float(X_PERIOD) * x
    t = float(T_HI) * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def sample_bc_t(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return float(T_HI) * torch.rand(int(n), 1, device=device, dtype=dtype)


def sample_ic_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.rand(int(n), 1, device=device, dtype=dtype)
    x = float(X_LO) + float(X_PERIOD) * x
    t = torch.zeros(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def grid_x_points(n: int) -> torch.Tensor:
    return torch.linspace(float(X_LO), float(X_HI), int(n) + 1, device=device, dtype=dtype)[:-1].unsqueeze(1)


def predict_snapshot(x_line: torch.Tensor, t_value: float) -> torch.Tensor:
    tcol = torch.full_like(x_line, float(t_value))
    return model(torch.cat([x_line, tcol], dim=1))


def make_grad_input(xt: torch.Tensor) -> torch.Tensor:
    return xt.detach().clone().requires_grad_(True)


def _input_grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grad is None:
        return torch.zeros_like(x, requires_grad=True)
    return grad


def ks_field_derivatives(
    model_fn,
    xt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not xt.requires_grad:
        raise RuntimeError("KS derivative inputs must already require gradients.")
    u = model_fn(xt)
    grad_u = _input_grad(u, xt)
    ux = grad_u[:, 0:1]
    ut = grad_u[:, 1:2]
    grad_ux = _input_grad(ux, xt)
    uxx = grad_ux[:, 0:1]
    grad_uxx = _input_grad(uxx, xt)
    uxxx = grad_uxx[:, 0:1]
    grad_uxxx = _input_grad(uxxx, xt)
    uxxxx = grad_uxxx[:, 0:1]
    return u, ut, ux, uxx, uxxx, uxxxx


def ks_residual(model_fn, xt: torch.Tensor) -> torch.Tensor:
    u, ut, ux, uxx, _uxxx, uxxxx = ks_field_derivatives(model_fn, xt)
    return ut + float(ALPHA) * u * ux + float(BETA) * uxx + float(GAMMA) * uxxxx


def load_reference_table(*, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, list[float], torch.Tensor]:
    data = load_official_ref_array(REF_FILENAME)
    order = np.lexsort((data[:, 1], data[:, 0]))
    data = data[order]
    x_vals = np.unique(data[:, 0]).astype(np.float32)
    t_vals = np.unique(data[:, 1]).astype(np.float32)
    nx = int(x_vals.shape[0])
    nt = int(t_vals.shape[0])
    if data.shape[0] != nx * nt:
        raise ValueError(
            f"Unexpected KS ref table shape {data.shape}; expected a dense grid with {nx * nt} rows."
        )
    x_grid = data[:, 0].reshape(nx, nt)
    t_grid = data[:, 1].reshape(nx, nt)
    if not np.allclose(x_grid[:, 0], x_vals) or not np.allclose(t_grid[0], t_vals):
        raise ValueError(f"Could not reshape KS ref table {REF_FILENAME} into an x-by-t grid.")
    values = data[:, 2].reshape(nx, nt)
    x_ref = torch.as_tensor(x_vals[:, None], device=device, dtype=dtype)
    ref_values = torch.as_tensor(values, device=device, dtype=dtype)
    times = [float(t) for t in t_vals.tolist()]
    return x_ref, times, ref_values


def periodic_bc_residual(model_fn, t_bc: torch.Tensor) -> torch.Tensor:
    x_left = torch.full_like(t_bc, float(X_LO))
    x_right = torch.full_like(t_bc, float(X_HI))
    xt_left = torch.cat([x_left, t_bc], dim=1)
    xt_right = torch.cat([x_right, t_bc], dim=1)
    u_l, _ut_l, ux_l, uxx_l, uxxx_l, _uxxxx_l = ks_field_derivatives(model_fn, xt_left)
    u_r, _ut_r, ux_r, uxx_r, uxxx_r, _uxxxx_r = ks_field_derivatives(model_fn, xt_right)
    return torch.cat([u_l - u_r, ux_l - ux_r, uxx_l - uxx_r, uxxx_l - uxxx_r], dim=1)


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    2,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)


class KuramotoSivashinskyAutogradProvider(nestynet.adaptors.AutogradAdaptor):
    def __init__(
        self,
        net,
        *,
        n_collocation: int,
        n_bc: int,
        n_ic: int,
        pde_weight: float,
        bc_weight: float,
        ic_weight: float,
        dtype: torch.dtype,
    ):
        super().__init__(net)
        self.n_collocation = int(n_collocation)
        self.n_bc = int(n_bc)
        self.n_ic = int(n_ic)
        self.pde_weight = float(pde_weight)
        self.bc_weight = float(bc_weight)
        self.ic_weight = float(ic_weight)
        self.dtype = dtype
        self._x = None
        self._tbc = None
        self._xic = None
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._x = make_grad_input(sample_xt(self.n_collocation, device=device, dtype=self.dtype))
        self._tbc = sample_bc_t(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        self._xic = sample_ic_xt(self.n_ic, device=device, dtype=self.dtype) if self.ic_weight > 0.0 and self.n_ic > 0 else None

    def _residual_vector(self, model_fn, x, tbc, xic):
        with torch.enable_grad():
            parts = [self.pde_weight * ks_residual(model_fn, x).reshape(-1)]
            if tbc is not None and self.bc_weight > 0.0:
                parts.append(self.bc_weight * periodic_bc_residual(model_fn, tbc).reshape(-1))
            if xic is not None and self.ic_weight > 0.0:
                parts.append(self.ic_weight * (initial_condition(xic) - model_fn(xic)).reshape(-1))
            return torch.cat(parts)

    def build_cache(self, data=None, **kw):
        with torch.enable_grad():
            res_flat = self._residual_flat_fn_from_inputs(self._x, self._tbc, self._xic)
            p_base, _ = self._params_buffers()
            r = res_flat(p_base)
            J_cols = torch.func.jacrev(res_flat)(p_base)
            rows = r.numel()
            cols = [J_cols[k].reshape(rows, -1) for k, _ in self.model.named_parameters()]
            J = torch.cat(cols, dim=1)
        return {
            "x": self._x,
            "y": torch.zeros(1, 1, device=self._x.device, dtype=self._x.dtype),
            "tbc": self._tbc,
            "xic": self._xic,
            "r": r,
            "J": J,
            "n_pde": int(self._x.size(0)),
            "n_bc": int(0 if self._tbc is None else 4 * self._tbc.size(0)),
            "n_ic": int(0 if self._xic is None else self._xic.size(0)),
            "S": 1,
            "Pseg": self.num_parameters(),
            "O": 1,
            "SegmentedModel": False,
        }

    def residuals(self, cache, *_args, track_grad=False, **_kw):
        r = cache["r"]
        return r if track_grad else r.detach()

    def _params_buffers(self):
        pd = {k: p.detach() for k, p in self.model.named_parameters()}
        bd = {k: b.detach() for k, b in self.model.named_buffers()}
        return pd, bd

    def _residual_flat_fn_from_inputs(self, x, tbc, xic):
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        def res_flat(pars):
            def model_fn(z):
                return torch.func.functional_call(self.model, (pars, buffers), (z,))

            return self._residual_vector(model_fn, x, tbc, xic)

        return res_flat

    def jvp(self, cache, v, out_dim=None, **kw):
        J = cache["J"]
        return J @ v.reshape(-1)

    def vjp(self, cache, w, out_dim=None, **kw):
        J = cache["J"]
        return (J.T @ w.reshape(-1)).unsqueeze(0)

    def dense(self, cache, out_dim=None):
        J = cache["J"]
        return (J.T @ J).unsqueeze(0)

    def diag(self, cache, out_dim=None):
        J = cache["J"]
        return J.square().sum(dim=0)


def ks_factory(_optim):
    provider = KuramotoSivashinskyAutogradProvider(
        model,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        n_ic=N_IC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        dtype=dtype,
    )
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def warmup_factory(_optim):
    xw = torch.linspace(float(X_LO), float(X_HI), WARMUP_POINTS + 1, device=device, dtype=dtype)[:-1].unsqueeze(1)
    tw = torch.zeros_like(xw)
    xtw = torch.cat([xw, tw], dim=1)
    yw = initial_condition(xtw)
    warm_loader = DataLoader(TensorDataset(xtw, yw), batch_size=WARMUP_POINTS, shuffle=False)
    warm_adapt = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(NUM_SEGMENTS, device=device),
    )
    warm_adapt.skip_jac_sanity = True
    return nestynet.optimizer.ResidualsModule(providers=[warm_adapt], dataloader=warm_loader, device=device)


def evaluate_metrics(
    *,
    x_ref: torch.Tensor,
    times: list[float],
    ref_values: torch.Tensor,
    xt_res: torch.Tensor,
) -> tuple[dict[str, float | dict[str, float]], torch.Tensor]:
    l2re_by_time: dict[str, float] = {}
    rmse_by_time: dict[str, float] = {}
    periodic_gap_by_time: dict[str, float] = {}
    periodic_slope_gap_by_time: dict[str, float] = {}

    with torch.no_grad():
        for idx, t_snap in enumerate(times):
            pred = predict_snapshot(x_ref, float(t_snap))
            true = ref_values[:, idx:idx + 1]
            key = f"{float(t_snap):.2f}"
            l2re_by_time[key] = relative_l2_error(pred, true)
            rmse_by_time[key] = rmse(pred, true)
            periodic_gap_by_time[key] = float(torch.abs(pred[0:1] - pred[-1:]).mean().item())

    with torch.enable_grad():
        for t_snap in times:
            key = f"{float(t_snap):.2f}"
            xt_left = make_grad_input(torch.tensor([[float(X_LO), float(t_snap)]], device=device, dtype=dtype))
            xt_right = make_grad_input(torch.tensor([[float(X_HI), float(t_snap)]], device=device, dtype=dtype))
            _u_l, _ut_l, ux_l, _uxx_l, _uxxx_l, _uxxxx_l = ks_field_derivatives(model, xt_left)
            _u_r, _ut_r, ux_r, _uxx_r, _uxxx_r, _uxxxx_r = ks_field_derivatives(model, xt_right)
            periodic_slope_gap_by_time[key] = float(torch.abs(ux_l - ux_r).mean().detach().item())

        r_dense = ks_residual(model, make_grad_input(xt_res))
        res_stats = residual_summary(r_dense.detach())

    mean_l2re = float(sum(l2re_by_time.values()) / max(1, len(l2re_by_time)))
    xt_ic = torch.cat([x_ref, torch.zeros_like(x_ref)], dim=1)
    initial_rmse = rmse(model(xt_ic), initial_condition(xt_ic))
    pred_all = torch.cat([predict_snapshot(x_ref, float(t_snap)) for t_snap in times], dim=1)
    validation_l2re = relative_l2_error(pred_all.reshape(-1, 1), ref_values.reshape(-1, 1))
    return (
        {
            "mean_l2re_snapshots": mean_l2re,
            "validation_l2re": validation_l2re,
            "l2re_by_time": l2re_by_time,
            "rmse_by_time": rmse_by_time,
            "initial_rmse": initial_rmse,
            "validation_ref_point_count": int(x_ref.size(0) * len(times)),
            "periodic_gap_by_time": periodic_gap_by_time,
            "periodic_slope_gap_by_time": periodic_slope_gap_by_time,
            "residual": res_stats,
        },
        r_dense,
    )


def main() -> int:
    params = list(model.parameters())
    warmup_loss = None
    t0 = time.perf_counter()

    if WARMUP_EPOCHS > 0:
        warm_cfg = LMConfig(verbose=False, iter_info=max(1, WARMUP_EPOCHS // 5), max_iter=WARMUP_EPOCHS)
        warm_optim = Predictive_LM_Optimizer(params, [warmup_factory], cfg=warm_cfg)
        for epoch in range(WARMUP_EPOCHS):
            warmup_loss, _ = warm_optim.step()
            if epoch % max(1, WARMUP_EPOCHS // 5) == 0:
                print(f"[{CASE_NAME} warmup] {epoch:5d}  chi2 = {warmup_loss:.3e}")
            if warm_optim.state["halt"]:
                break

    x_ref, times, ref_values = load_reference_table(device=device, dtype=dtype)
    x_plot = x_ref
    plot_idx = sorted({0, len(times) // 3, (2 * len(times)) // 3, len(times) - 1})
    xg = grid_x_points(GRID_N)
    tg = torch.linspace(float(T_LO), float(T_HI), GRID_NT, device=device, dtype=dtype)
    X, T = torch.meshgrid(xg.squeeze(1), tg, indexing="ij")
    xt_res = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    residual_module = ks_factory(None)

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
        adam_stage_metrics, _ = evaluate_metrics(x_ref=x_ref, times=times, ref_values=ref_values, xt_res=xt_res)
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
        optim = Predictive_LM_Optimizer(params, [ks_factory], cfg=cfg)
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
        adam_continue_metrics, _ = evaluate_metrics(x_ref=x_ref, times=times, ref_values=ref_values, xt_res=xt_res)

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
        optim = Predictive_LM_Optimizer(params, [ks_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    wall_s = time.perf_counter() - t0
    final_metrics, r_dense = evaluate_metrics(x_ref=x_ref, times=times, ref_values=ref_values, xt_res=xt_res)
    if OPT_SCHEDULE == "adam_compare":
        protocol = {
            "kind": "adam_continue_vs_adam_lm",
            "primary_metric_name": "mean_l2re_snapshots",
            "shared_warmup": {
                "epochs": WARMUP_EPOCHS,
                "final_loss": None if warmup_loss is None else float(warmup_loss),
            },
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
        "fidelity": "official_kuramoto_sivashinsky_input_autograd",
        "device": str(device),
        "seed": env_int("PINNACLE_KS_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "x_lo": X_LO,
            "x_hi": X_HI,
            "t_lo": T_LO,
            "t_hi": T_HI,
            "alpha": ALPHA,
            "beta": BETA,
            "gamma": GAMMA,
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
            "warmup_epochs": WARMUP_EPOCHS,
            "warmup_points": WARMUP_POINTS,
            "lm_epochs": LM_EPOCHS,
            "ref_file": REF_FILENAME,
            "official_repo": official_repo_status(),
        },
        "metrics": {
            **final_metrics,
            "warmup_final_loss": None if warmup_loss is None else float(warmup_loss),
            "adam_final_loss": adam_final_loss,
            "adam_continue_final_loss": adam_continue_loss,
            "lm_final_loss": None if final_loss is None else float(final_loss),
            "final_loss": (
                float(final_loss)
                if final_loss is not None
                else (None if adam_final_loss is None else float(adam_final_loss))
            ),
        },
    }
    if protocol is not None:
        payload["protocol"] = protocol
    summary_path = write_summary(SUMMARY_PATH, payload)
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage mean snapshot L2RE = {adam_stage_metrics['mean_l2re_snapshots']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue mean snapshot L2RE = {adam_continue_metrics['mean_l2re_snapshots']:.3e}")
    print(f"[{CASE_NAME}] mean snapshot L2RE = {final_metrics['mean_l2re_snapshots']:.3e}")
    print(f"[{CASE_NAME}] validation L2RE = {final_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ["k", "tab:blue", "tab:orange", "tab:green"]
        x_np = x_plot.detach().cpu().numpy().reshape(-1)
        for color, idx in zip(colors, plot_idx):
            t_snap = times[idx]
            pred = predict_snapshot(x_plot, float(t_snap)).detach().cpu().numpy().reshape(-1)
            true = ref_values[:, idx].detach().cpu().numpy().reshape(-1)
            ax.plot(x_np, true, color=color, linewidth=2, alpha=0.75, label=f"ref t={t_snap:.3f}")
            ax.plot(x_np, pred, color=color, linestyle="--", linewidth=1.5, label=f"model t={t_snap:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x,t)")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        out1 = EXAMPLE_DIR / "kuramoto_sivashinsky_snapshots.png"
        fig.tight_layout()
        fig.savefig(out1, dpi=150)
        print(f"[{CASE_NAME}] saved {out1}")

        fig2, ax2 = plt.subplots(figsize=(7, 3))
        resid_img = r_dense.view(GRID_N, GRID_NT).abs().detach().cpu().numpy()
        im = ax2.imshow(
            resid_img.T,
            origin="lower",
            aspect="auto",
            extent=[float(X_LO), float(X_HI), float(T_LO), float(T_HI)],
        )
        ax2.set_xlabel("x")
        ax2.set_ylabel("t")
        ax2.set_title("|PDE residual|")
        fig2.colorbar(im, ax=ax2, shrink=0.85)
        out2 = EXAMPLE_DIR / "kuramoto_sivashinsky_residual.png"
        fig2.tight_layout()
        fig2.savefig(out2, dpi=150)
        print(f"[{CASE_NAME}] saved {out2}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
