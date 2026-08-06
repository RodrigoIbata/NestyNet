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
from official_assets import load_official_comsol_time_table, official_repo_status

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Burgers1d"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_BURGERS_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_BURGERS_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


X_LO = -1.0
X_HI = 1.0
T_LO = 0.0
T_HI = 1.0
REF_FILENAME = "burgers1d.dat"

NUM_SEGMENTS = env_int("PINNACLE_BURGERS_NUM_SEGMENTS", 10)
MODEL_SCALE = env_float("PINNACLE_BURGERS_MODEL_SCALE", 0.1)
NU = env_float("PINNACLE_BURGERS_NU", 0.01 / math.pi)
N_COLLOCATION = env_int("PINNACLE_BURGERS_COLL", 2048)
N_BC = env_int("PINNACLE_BURGERS_N_BC", 1024)
N_IC = env_int("PINNACLE_BURGERS_N_IC", 1024)
PDE_WEIGHT = env_float("PINNACLE_BURGERS_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_BURGERS_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_BURGERS_IC_WEIGHT", 35.0)
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_BURGERS_OPT_SCHEDULE",
    os.environ.get("PINNACLE_BURGERS_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
LM_EPOCHS = env_int("PINNACLE_BURGERS_LM_EPOCHS", env_int("PINNACLE_BURGERS_EPOCHS", 120))
ADAM_EPOCHS = env_int("PINNACLE_BURGERS_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_BURGERS_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_BURGERS_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_BURGERS_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_BURGERS_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_BURGERS_PRINT_EVERY", 25)
WARMUP_EPOCHS = env_int("PINNACLE_BURGERS_WARMUP_EPOCHS", 120)
WARMUP_POINTS = env_int("PINNACLE_BURGERS_WARMUP_POINTS", 512)
EVAL_NT = env_int("PINNACLE_BURGERS_EVAL_NT", 96)
FD_EPS_X = env_float("PINNACLE_BURGERS_FD_EPS_X", 1e-2)
FD_EPS_T = env_float("PINNACLE_BURGERS_FD_EPS_T", 1e-2)
SUMMARY_PATH = EXAMPLE_DIR / "burgers1d_summary.json"


def initial_condition(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    return -torch.sin(math.pi * x)


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.rand(int(n), 1, device=device, dtype=dtype)
    t = torch.rand(int(n), 1, device=device, dtype=dtype)
    x_lo = float(X_LO) + float(FD_EPS_X)
    x_hi = float(X_HI) - float(FD_EPS_X)
    if x_hi <= x_lo:
        x_lo, x_hi = float(X_LO), float(X_HI)
    t_lo = float(T_LO) + float(FD_EPS_T)
    t_hi = float(T_HI) - float(FD_EPS_T)
    if t_hi <= t_lo:
        t_lo, t_hi = float(T_LO), float(T_HI)
    x = x_lo + (x_hi - x_lo) * x
    t = t_lo + (t_hi - t_lo) * t
    return torch.cat([x, t], dim=1)


def sample_ic_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.rand(int(n), 1, device=device, dtype=dtype)
    x = X_LO + (X_HI - X_LO) * x
    t = torch.zeros(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def boundary_grid(n_per_side: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    t = torch.linspace(T_LO, T_HI, int(n_per_side), device=device, dtype=dtype)
    left = torch.stack([torch.full_like(t, float(X_LO)), t], dim=1)
    right = torch.stack([torch.full_like(t, float(X_HI)), t], dim=1)
    return torch.cat([left, right], dim=0)


def sample_boundary_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    n = int(n)
    n_left = n // 2 + n % 2
    n_right = n // 2
    t_left = torch.rand(n_left, 1, device=device, dtype=dtype)
    t_right = torch.rand(n_right, 1, device=device, dtype=dtype)
    left = torch.cat([torch.full_like(t_left, float(X_LO)), t_left], dim=1)
    right = torch.cat([torch.full_like(t_right, float(X_HI)), t_right], dim=1)
    return torch.cat([left, right], dim=0)


def _shift_axis(xt: torch.Tensor, axis: int, delta: float) -> torch.Tensor:
    out = xt.clone()
    out[:, axis] = out[:, axis] + float(delta)
    return out


def burgers_pde_residual(model_fn, xt: torch.Tensor) -> torch.Tensor:
    u0 = model_fn(xt)
    xp = _shift_axis(xt, 0, +FD_EPS_X)
    xm = _shift_axis(xt, 0, -FD_EPS_X)
    tp = _shift_axis(xt, 1, +FD_EPS_T)
    tm = _shift_axis(xt, 1, -FD_EPS_T)

    u_xp = model_fn(xp)
    u_xm = model_fn(xm)
    u_tp = model_fn(tp)
    u_tm = model_fn(tm)

    u_x = (u_xp - u_xm) / (2.0 * FD_EPS_X)
    u_t = (u_tp - u_tm) / (2.0 * FD_EPS_T)
    u_xx = (u_xp - 2.0 * u0 + u_xm) / (FD_EPS_X ** 2)
    return u_t + u0 * u_x - float(NU) * u_xx


def load_reference_snapshots(*, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, list[float], torch.Tensor]:
    x_ref_np, times_np, values_np = load_official_comsol_time_table(REF_FILENAME)
    x_ref = torch.as_tensor(x_ref_np, device=device, dtype=dtype)
    values = torch.as_tensor(values_np, device=device, dtype=dtype)
    times = [float(t) for t in times_np.tolist()]
    return x_ref, times, values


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


class Burgers1DAutogradProvider(nestynet.adaptors.AutogradAdaptor):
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
        self._xbc = None
        self._xic = None
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._x = sample_xt(self.n_collocation, device=device, dtype=self.dtype)
        self._xbc = sample_boundary_xt(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        self._xic = sample_ic_xt(self.n_ic, device=device, dtype=self.dtype) if self.ic_weight > 0.0 and self.n_ic > 0 else None

    def _residual_vector(self, model_fn, x, xbc, xic):
        parts = [self.pde_weight * burgers_pde_residual(model_fn, x).reshape(-1)]
        if xbc is not None and self.bc_weight > 0.0:
            parts.append(self.bc_weight * (-model_fn(xbc)).reshape(-1))
        if xic is not None and self.ic_weight > 0.0:
            parts.append(self.ic_weight * (initial_condition(xic) - model_fn(xic)).reshape(-1))
        return torch.cat(parts)

    def build_cache(self, data=None, **kw):
        r = self._residual_vector(self.model, self._x, self._xbc, self._xic)
        return {
            "x": self._x,
            "y": torch.zeros(1, 1, device=self._x.device, dtype=self._x.dtype),
            "xbc": self._xbc,
            "xic": self._xic,
            "r": r,
            "n_pde": int(self._x.size(0)),
            "n_bc": int(0 if self._xbc is None else self._xbc.size(0)),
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

    def _residual_flat_fn(self, cache):
        x = cache["x"]
        xbc = cache["xbc"]
        xic = cache["xic"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        def res_flat(pars):
            def model_fn(z):
                return torch.func.functional_call(self.model, (pars, buffers), (z,))

            return self._residual_vector(model_fn, x, xbc, xic)

        return res_flat

    def jvp(self, cache, v, out_dim=None, **kw):
        res_flat = self._residual_flat_fn(cache)
        p_base, _ = self._params_buffers()
        vec_leaf = self._vec_to_tree(v.flatten(), self._param_tup)
        p_tan = {k: t for (k, _), t in zip(self.model.named_parameters(), vec_leaf)}
        _, jv = torch.func.jvp(res_flat, (p_base,), (p_tan,))
        return jv.reshape(-1)

    def vjp(self, cache, w, out_dim=None, **kw):
        res_flat = self._residual_flat_fn(cache)
        p_base, _ = self._params_buffers()
        _, vjp_fn = torch.func.vjp(res_flat, p_base)
        grad_tree = vjp_fn(w.reshape(-1))[0]
        grad_vec = self._tree_to_vec([grad_tree[k] for k, _ in self.model.named_parameters()])
        return grad_vec.unsqueeze(0)

    def dense(self, cache, out_dim=None):
        res_flat = self._residual_flat_fn(cache)
        p_base, _ = self._params_buffers()
        J_cols = torch.func.jacrev(res_flat)(p_base)
        rows = res_flat(p_base).numel()
        cols = [J_cols[k].reshape(rows, -1) for k, _ in self.model.named_parameters()]
        J = torch.cat(cols, dim=1)
        return (J.T @ J).unsqueeze(0)

    def diag(self, cache, out_dim=None):
        return self.dense(cache, out_dim=out_dim)[0].diagonal()


def burgers_factory(_optim):
    provider = Burgers1DAutogradProvider(
        model,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        n_ic=N_IC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def warmup_factory(_optim):
    x = torch.linspace(X_LO, X_HI, WARMUP_POINTS, device=device, dtype=dtype).unsqueeze(1)
    t = torch.zeros_like(x)
    xt = torch.cat([x, t], dim=1)
    y = initial_condition(xt)
    warm_loader = DataLoader(TensorDataset(xt, y), batch_size=xt.size(0), shuffle=False)
    warm_adapt = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(NUM_SEGMENTS, device=device),
    )
    warm_adapt.skip_jac_sanity = True
    return nestynet.optimizer.ResidualsModule(providers=[warm_adapt], dataloader=warm_loader, device=device)


def predict_snapshot(x_line: torch.Tensor, t_value: float) -> torch.Tensor:
    tcol = torch.full((x_line.size(0), 1), float(t_value), device=x_line.device, dtype=x_line.dtype)
    return seg_adapt.forward(torch.cat([x_line, tcol], dim=1))


def evaluate_metrics(
    *,
    x_ref: torch.Tensor,
    times: list[float],
    ref_values: torch.Tensor,
    x_bc_eval: torch.Tensor,
    xt_grid: torch.Tensor,
) -> tuple[dict[str, float | dict[str, float]], torch.Tensor]:
    l2re_by_time: dict[str, float] = {}
    rmse_by_time: dict[str, float] = {}

    with torch.no_grad():
        for idx, t_snap in enumerate(times):
            pred = predict_snapshot(x_ref, t_snap)
            ref = ref_values[:, idx:idx + 1]
            key = f"{t_snap:.2f}"
            l2re_by_time[key] = relative_l2_error(pred, ref)
            rmse_by_time[key] = rmse(pred, ref)

        x_ic_eval = torch.cat([x_ref, torch.zeros_like(x_ref)], dim=1)
        ic_rmse = rmse(seg_adapt.forward(x_ic_eval), initial_condition(x_ic_eval))
        bc_rmse = rmse(seg_adapt.forward(x_bc_eval), torch.zeros(x_bc_eval.size(0), 1, device=device, dtype=dtype))

    r_dense = burgers_pde_residual(seg_adapt.forward, xt_grid)
    res_stats = residual_summary(r_dense.detach())
    mean_l2re = float(sum(l2re_by_time.values()) / max(1, len(l2re_by_time)))
    return (
        {
            "mean_l2re_snapshots": mean_l2re,
            "l2re_by_time": l2re_by_time,
            "rmse_by_time": rmse_by_time,
            "boundary_rmse": bc_rmse,
            "initial_rmse": ic_rmse,
            "validation_ref_point_count": int(x_ref.size(0) * len(times)),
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

    x_ref, times, ref_values = load_reference_snapshots(device=device, dtype=dtype)
    xg_lo = float(X_LO) + float(FD_EPS_X)
    xg_hi = float(X_HI) - float(FD_EPS_X)
    if xg_hi <= xg_lo:
        xg_lo, xg_hi = float(X_LO), float(X_HI)
    tg_lo = float(T_LO) + float(FD_EPS_T)
    tg_hi = float(T_HI) - float(FD_EPS_T)
    if tg_hi <= tg_lo:
        tg_lo, tg_hi = float(T_LO), float(T_HI)
    xg = torch.linspace(xg_lo, xg_hi, int(x_ref.size(0)), device=device, dtype=dtype)
    tg = torch.linspace(tg_lo, tg_hi, EVAL_NT, device=device, dtype=dtype)
    X, T = torch.meshgrid(xg, tg, indexing="ij")
    xt_grid = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)
    x_bc_eval = boundary_grid(max(2, N_BC // 2), device=device, dtype=dtype)
    residual_module = burgers_factory(None)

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
        adam_stage_metrics, _ = evaluate_metrics(
            x_ref=x_ref,
            times=times,
            ref_values=ref_values,
            x_bc_eval=x_bc_eval,
            xt_grid=xt_grid,
        )
    else:
        adam_wall_s = 0.0

    final_loss = None
    lm_wall_s = 0.0
    if OPT_SCHEDULE in {"lm", "adam_lm"} and LM_EPOCHS > 0:
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            max_iter=LM_EPOCHS,
            LM_strategy="direct_solve",
            chisq_tol=1e-12,
            max_lam_at_cap_rejects=240,
            use_rho_with_marquardt=True,
            rho_hi=0.6,
            rho_lo=0.1,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, [burgers_factory], cfg=cfg)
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
        adam_continue_metrics, _ = evaluate_metrics(
            x_ref=x_ref,
            times=times,
            ref_values=ref_values,
            x_bc_eval=x_bc_eval,
            xt_grid=xt_grid,
        )

        model.load_state_dict(fork_state)
        restore_rng_state(fork_rng_state)
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            max_iter=LM_EPOCHS,
            LM_strategy="direct_solve",
            chisq_tol=1e-12,
            max_lam_at_cap_rejects=240,
            use_rho_with_marquardt=True,
            rho_hi=0.6,
            rho_lo=0.1,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, [burgers_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    wall_s = time.perf_counter() - t0
    final_metrics, r_dense = evaluate_metrics(
        x_ref=x_ref,
        times=times,
        ref_values=ref_values,
        x_bc_eval=x_bc_eval,
        xt_grid=xt_grid,
    )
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
        "fidelity": "exact_official_burgers1d",
        "device": str(device),
        "seed": env_int("PINNACLE_BURGERS_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "nu": NU,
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
            "fd_eps_x": FD_EPS_X,
            "fd_eps_t": FD_EPS_T,
            "warmup_epochs": WARMUP_EPOCHS,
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
    print(f"[{CASE_NAME}] boundary RMSE = {final_metrics['boundary_rmse']:.3e}")
    print(f"[{CASE_NAME}] initial RMSE = {final_metrics['initial_rmse']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        plot_indices = np.linspace(0, len(times) - 1, 5, dtype=int)
        plot_indices = sorted(set(int(i) for i in plot_indices))
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(plot_indices)))
        x_np = x_ref.detach().cpu().numpy().reshape(-1)
        for color, idx in zip(colors, plot_indices):
            t_snap = float(times[idx])
            ref = ref_values[:, idx].detach().cpu().numpy().reshape(-1)
            pred = predict_snapshot(x_ref, t_snap).detach().cpu().numpy().reshape(-1)
            ax.plot(x_np, ref, color=color, linewidth=2, alpha=0.8, label=f"ref t={t_snap:.1f}")
            ax.plot(x_np, pred, color=color, linestyle="--", linewidth=1.4, label=f"model t={t_snap:.1f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x,t)")
        ax.set_xlim(X_LO, X_HI)
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        out1 = EXAMPLE_DIR / "burgers1d_snapshots.png"
        fig.tight_layout()
        fig.savefig(out1, dpi=150)
        print(f"[{CASE_NAME}] saved {out1}")

        fig2, ax2 = plt.subplots(figsize=(7, 3))
        resid_img = r_dense.detach().abs().view(x_ref.size(0), EVAL_NT).cpu().numpy()
        im = ax2.imshow(
            resid_img.T,
            origin="lower",
            aspect="auto",
            extent=[xg_lo, xg_hi, tg_lo, tg_hi],
        )
        ax2.set_xlabel("x")
        ax2.set_ylabel("t")
        ax2.set_title("|PDE residual|")
        fig2.colorbar(im, ax=ax2, shrink=0.85)
        out2 = EXAMPLE_DIR / "burgers1d_residual.png"
        fig2.tight_layout()
        fig2.savefig(out2, dpi=150)
        print(f"[{CASE_NAME}] saved {out2}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
