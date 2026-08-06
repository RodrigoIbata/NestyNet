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
import torch.nn.functional as F
from torch.utils.data import DataLoader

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
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "HInv"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_HINV_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_HINV_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_HINV_NUM_SEGMENTS", 8)
MODEL_SCALE = env_float("PINNACLE_HINV_MODEL_SCALE", 0.1)
COEFF_FLOOR = env_float("PINNACLE_HINV_COEFF_FLOOR", 0.05)
COEFF_INIT_BIAS = env_float("PINNACLE_HINV_COEFF_INIT_BIAS", 1.0)
T_MAX = env_float("PINNACLE_HINV_T_MAX", 2.0)
DECAY = env_float("PINNACLE_HINV_DECAY", 0.45)
U_LOW_AMP = env_float("PINNACLE_HINV_U_LOW_AMP", 1.0)
U_HIGH_AMP = env_float("PINNACLE_HINV_U_HIGH_AMP", 0.35)
U_LOW_MODE_X = env_int("PINNACLE_HINV_U_LOW_MODE_X", 1)
U_LOW_MODE_Y = env_int("PINNACLE_HINV_U_LOW_MODE_Y", 1)
U_HIGH_MODE_X = env_int("PINNACLE_HINV_U_HIGH_MODE_X", 2)
U_HIGH_MODE_Y = env_int("PINNACLE_HINV_U_HIGH_MODE_Y", 1)
A_BASE = env_float("PINNACLE_HINV_A_BASE", 1.40)
A_AMP = env_float("PINNACLE_HINV_A_AMP", 0.30)
A_MODE_X = env_int("PINNACLE_HINV_A_MODE_X", 1)
A_MODE_Y = env_int("PINNACLE_HINV_A_MODE_Y", 2)
N_COLLOCATION = env_int("PINNACLE_HINV_COLL", 768)
N_BC = env_int("PINNACLE_HINV_N_BC", 256)
N_IC = env_int("PINNACLE_HINV_N_IC", 256)
N_OBS = env_int("PINNACLE_HINV_N_OBS", 256)
OBS_NOISE_STD = env_float("PINNACLE_HINV_OBS_NOISE_STD", 0.01)
PDE_WEIGHT = env_float("PINNACLE_HINV_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_HINV_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_HINV_IC_WEIGHT", 20.0)
OBS_WEIGHT = env_float("PINNACLE_HINV_OBS_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_HINV_EPOCHS", 120)
PRINT_EVERY = env_int("PINNACLE_HINV_PRINT_EVERY", 10)
FD_EPS_X = env_float("PINNACLE_HINV_FD_EPS_X", 1e-2)
FD_EPS_Y = env_float("PINNACLE_HINV_FD_EPS_Y", 1e-2)
FD_EPS_T = env_float("PINNACLE_HINV_FD_EPS_T", 1e-2)
N_VAL = env_int("PINNACLE_HINV_N_VAL", 2048)
GRID_N = env_int("PINNACLE_HINV_GRID_N", 96)
SUMMARY_PATH = EXAMPLE_DIR / "heat_inverse_summary.json"


def sine_mode(xt: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xt[:, 0:1]
    y = xt[:, 1:2]
    return torch.sin(float(mode_x) * math.pi * x) * torch.sin(float(mode_y) * math.pi * y)


def cosine_mode(xy: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.cos(float(mode_x) * math.pi * x) * torch.cos(float(mode_y) * math.pi * y)


def exact_state(xt: torch.Tensor) -> torch.Tensor:
    t = xt[:, 2:3]
    spatial = (
        U_LOW_AMP * sine_mode(xt, U_LOW_MODE_X, U_LOW_MODE_Y)
        + U_HIGH_AMP * sine_mode(xt, U_HIGH_MODE_X, U_HIGH_MODE_Y)
    )
    return torch.exp(-DECAY * t) * spatial


def _xy_from_any(z: torch.Tensor) -> torch.Tensor:
    return z[:, :2] if z.size(1) >= 2 else z


def exact_coefficient(z: torch.Tensor) -> torch.Tensor:
    xy = _xy_from_any(z)
    return A_BASE + A_AMP * cosine_mode(xy, A_MODE_X, A_MODE_Y)


def sample_interior_xy(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x_lo = float(FD_EPS_X)
    x_hi = 1.0 - float(FD_EPS_X)
    y_lo = float(FD_EPS_Y)
    y_hi = 1.0 - float(FD_EPS_Y)
    if x_hi <= x_lo:
        x_lo, x_hi = 0.0, 1.0
    if y_hi <= y_lo:
        y_lo, y_hi = 0.0, 1.0
    xy = sample_hypercube(int(n), dim=2, device=device, dtype=dtype)
    xy[:, 0] = float(x_lo) + (float(x_hi) - float(x_lo)) * xy[:, 0]
    xy[:, 1] = float(y_lo) + (float(y_hi) - float(y_lo)) * xy[:, 1]
    return xy


def sample_interior_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    xy = sample_interior_xy(int(n), device=device, dtype=dtype)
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


def grid_xy_points(n: int) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, int(n), device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, int(n), device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    return torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)


def grid_state_slice(t_value: float) -> torch.Tensor:
    xy = grid_xy_points(GRID_N)
    t = torch.full((xy.size(0), 1), float(t_value), device=device, dtype=dtype)
    return torch.cat([xy, t], dim=1)


def _shift_axis(xt: torch.Tensor, axis: int, delta: float) -> torch.Tensor:
    out = xt.clone()
    out[:, axis] = out[:, axis] + float(delta)
    return out


class HeatInverseJointModel(torch.nn.Module):
    def __init__(self, state_model: torch.nn.Module, coeff_raw_model: torch.nn.Module):
        super().__init__()
        self.state_model = state_model
        self.coeff_raw_model = coeff_raw_model

    def coefficient(self, z: torch.Tensor) -> torch.Tensor:
        xy = _xy_from_any(z)
        raw = self.coeff_raw_model(xy)
        return COEFF_FLOOR + F.softplus(raw + COEFF_INIT_BIAS)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        u = self.state_model(xt)
        a = self.coefficient(xt)
        return torch.cat([u, a], dim=1)


def fd_heat_operator(model_fn, xt: torch.Tensor) -> torch.Tensor:
    ua0 = model_fn(xt)
    xp = _shift_axis(xt, 0, +FD_EPS_X)
    xm = _shift_axis(xt, 0, -FD_EPS_X)
    yp = _shift_axis(xt, 1, +FD_EPS_Y)
    ym = _shift_axis(xt, 1, -FD_EPS_Y)
    tp = _shift_axis(xt, 2, +FD_EPS_T)
    tm = _shift_axis(xt, 2, -FD_EPS_T)

    ua_xp = model_fn(xp)
    ua_xm = model_fn(xm)
    ua_yp = model_fn(yp)
    ua_ym = model_fn(ym)
    ua_tp = model_fn(tp)
    ua_tm = model_fn(tm)

    u0 = ua0[:, 0:1]
    a0 = ua0[:, 1:2]
    u_t = (ua_tp[:, 0:1] - ua_tm[:, 0:1]) / (2.0 * FD_EPS_T)
    u_xx = (ua_xp[:, 0:1] - 2.0 * u0 + ua_xm[:, 0:1]) / (FD_EPS_X ** 2)
    u_yy = (ua_yp[:, 0:1] - 2.0 * u0 + ua_ym[:, 0:1]) / (FD_EPS_Y ** 2)
    return u_t - a0 * (u_xx + u_yy)


def exact_joint(xt: torch.Tensor) -> torch.Tensor:
    return torch.cat([exact_state(xt), exact_coefficient(xt)], dim=1)


def source_term(xt: torch.Tensor) -> torch.Tensor:
    return fd_heat_operator(exact_joint, xt)


def fd_pde_residual(model_fn, xt: torch.Tensor) -> torch.Tensor:
    return fd_heat_operator(model_fn, xt) - source_term(xt)


state_model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    3,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)
coeff_raw_model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    2,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)
joint_model = HeatInverseJointModel(state_model, coeff_raw_model).to(device).to(dtype)


def build_observation_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_obs = sample_interior_xt(N_OBS, device=device, dtype=dtype)
    y_clean = exact_state(x_obs)
    if OBS_NOISE_STD > 0.0:
        y_obs = y_clean + OBS_NOISE_STD * torch.randn_like(y_clean)
    else:
        y_obs = y_clean.clone()
    return x_obs, y_obs, y_clean


OBS_X, OBS_Y, OBS_Y_CLEAN = build_observation_tensors()
OBS_DATASET = PhysDataset(X_data=OBS_X, y_data=OBS_Y, Nxvars=3)
OBS_LOADER = DataLoader(OBS_DATASET, batch_size=len(OBS_DATASET), shuffle=False)


class HeatInverseAutogradProvider(nestynet.adaptors.AutogradAdaptor):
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
        obs_weight: float,
        dtype: torch.dtype,
    ):
        super().__init__(net)
        self.n_collocation = int(n_collocation)
        self.n_bc = int(n_bc)
        self.n_ic = int(n_ic)
        self.pde_weight = float(pde_weight)
        self.bc_weight = float(bc_weight)
        self.ic_weight = float(ic_weight)
        self.obs_weight = float(obs_weight)
        self.dtype = dtype
        self._x = None
        self._xbc = None
        self._xic = None
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._x = sample_interior_xt(self.n_collocation, device=device, dtype=self.dtype)
        self._xbc = sample_boundary_xt(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        self._xic = sample_ic_xt(self.n_ic, device=device, dtype=self.dtype) if self.ic_weight > 0.0 and self.n_ic > 0 else None

    def _residual_vector(self, model_fn, x, xbc, xic, x_obs, y_obs):
        parts = [self.pde_weight * fd_pde_residual(model_fn, x).reshape(-1)]
        if xbc is not None and self.bc_weight > 0.0:
            u_bc = model_fn(xbc)[:, 0:1]
            parts.append(self.bc_weight * (exact_state(xbc) - u_bc).reshape(-1))
        if xic is not None and self.ic_weight > 0.0:
            u_ic = model_fn(xic)[:, 0:1]
            parts.append(self.ic_weight * (exact_state(xic) - u_ic).reshape(-1))
        if x_obs is not None and y_obs is not None and self.obs_weight > 0.0:
            u_obs = model_fn(x_obs)[:, 0:1]
            parts.append(self.obs_weight * (y_obs - u_obs).reshape(-1))
        return torch.cat(parts)

    def build_cache(self, data=None, **kw):
        x_obs = None
        y_obs = None
        if data is not None:
            x_obs = data[0]
            y_obs = data[1]
        r = self._residual_vector(self.model, self._x, self._xbc, self._xic, x_obs, y_obs)
        return {
            "x": self._x,
            "y": torch.zeros(1, 1, device=self._x.device, dtype=self._x.dtype),
            "xbc": self._xbc,
            "xic": self._xic,
            "x_obs": x_obs,
            "y_obs": y_obs,
            "r": r,
            "n_pde": int(self._x.size(0)),
            "n_bc": int(0 if self._xbc is None else self._xbc.size(0)),
            "n_ic": int(0 if self._xic is None else self._xic.size(0)),
            "n_obs": int(0 if x_obs is None else x_obs.size(0)),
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
        x_obs = cache["x_obs"]
        y_obs = cache["y_obs"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        def res_flat(pars):
            def model_fn(z):
                return torch.func.functional_call(self.model, (pars, buffers), (z,))

            return self._residual_vector(model_fn, x, xbc, xic, x_obs, y_obs)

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
        R = res_flat(p_base).numel()
        cols = [J_cols[k].reshape(R, -1) for k, _ in self.model.named_parameters()]
        J = torch.cat(cols, dim=1)
        return (J.T @ J).unsqueeze(0)

    def diag(self, cache, out_dim=None):
        return self.dense(cache, out_dim=out_dim)[0].diagonal()


def hinv_factory(_optim):
    provider = HeatInverseAutogradProvider(
        joint_model,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        n_ic=N_IC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        obs_weight=OBS_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=OBS_LOADER, device=device)


def main() -> int:
    cfg = LMConfig(
        verbose=False,
        iter_info=PRINT_EVERY,
        LM_strategy="direct_solve",
        max_iter=MAX_EPOCHS,
        chisq_tol=1e-12,
    )
    params = list(joint_model.parameters())
    t0 = time.perf_counter()
    optim = Predictive_LM_Optimizer(params, [hinv_factory], cfg=cfg)

    final_loss = None
    for epoch in range(MAX_EPOCHS):
        final_loss, _ = optim.step()
        if epoch % PRINT_EVERY == 0:
            print(f"[{CASE_NAME}] {epoch:5d}  chi2 = {final_loss:.3e}")
        if optim.state["halt"]:
            break
    wall_s = time.perf_counter() - t0

    with torch.no_grad():
        x_val = sample_interior_xt(N_VAL, device=device, dtype=dtype)
        pred_state = joint_model(x_val)[:, 0:1]
        true_state = exact_state(x_val)
        state_l2re = relative_l2_error(pred_state, true_state)
        state_rmse = rmse(pred_state, true_state)

        xy_val = sample_interior_xy(N_VAL, device=device, dtype=dtype)
        pred_coeff = joint_model.coefficient(xy_val)
        true_coeff = exact_coefficient(xy_val)
        coeff_l2re = relative_l2_error(pred_coeff, true_coeff)
        coeff_rmse = rmse(pred_coeff, true_coeff)

        x_bc = sample_boundary_xt(max(256, N_BC), device=device, dtype=dtype)
        bc_rmse = rmse(joint_model(x_bc)[:, 0:1], exact_state(x_bc))

        x_ic = sample_ic_xt(max(256, N_IC), device=device, dtype=dtype)
        ic_rmse = rmse(joint_model(x_ic)[:, 0:1], exact_state(x_ic))

        obs_pred = joint_model(OBS_X)[:, 0:1]
        obs_rmse_noisy = rmse(obs_pred, OBS_Y)
        obs_rmse_clean = rmse(obs_pred, OBS_Y_CLEAN)

        x_res = sample_interior_xt(max(512, N_VAL // 2), device=device, dtype=dtype)
        res_stats = residual_summary(fd_pde_residual(joint_model, x_res))

        time_slices = [0.0, 0.5 * T_MAX, T_MAX]
        state_l2re_by_time: dict[str, float] = {}
        for t_snap in time_slices:
            xt_slice = grid_state_slice(t_snap)
            state_l2re_by_time[f"{t_snap:.2f}"] = relative_l2_error(
                joint_model(xt_slice)[:, 0:1],
                exact_state(xt_slice),
            )

        coeff_min = float(pred_coeff.min().item())
        coeff_max = float(pred_coeff.max().item())

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_heat_inverse",
        "device": str(device),
        "seed": env_int("PINNACLE_HINV_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(joint_model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "coeff_floor": COEFF_FLOOR,
            "coeff_init_bias": COEFF_INIT_BIAS,
            "t_max": T_MAX,
            "decay": DECAY,
            "u_low_amp": U_LOW_AMP,
            "u_high_amp": U_HIGH_AMP,
            "u_low_mode": [U_LOW_MODE_X, U_LOW_MODE_Y],
            "u_high_mode": [U_HIGH_MODE_X, U_HIGH_MODE_Y],
            "a_base": A_BASE,
            "a_amp": A_AMP,
            "a_mode": [A_MODE_X, A_MODE_Y],
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "n_obs": N_OBS,
            "obs_noise_std": OBS_NOISE_STD,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "obs_weight": OBS_WEIGHT,
            "epochs": MAX_EPOCHS,
            "fd_eps_x": FD_EPS_X,
            "fd_eps_y": FD_EPS_Y,
            "fd_eps_t": FD_EPS_T,
        },
        "metrics": {
            "state_validation_l2re": state_l2re,
            "coefficient_validation_l2re": coeff_l2re,
            "state_validation_rmse": state_rmse,
            "coefficient_validation_rmse": coeff_rmse,
            "boundary_rmse": bc_rmse,
            "initial_rmse": ic_rmse,
            "observation_rmse_noisy": obs_rmse_noisy,
            "observation_rmse_clean": obs_rmse_clean,
            "coefficient_pred_min": coeff_min,
            "coefficient_pred_max": coeff_max,
            "state_l2re_by_time": state_l2re_by_time,
            "residual": res_stats,
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] state validation L2RE = {state_l2re:.3e}")
    print(f"[{CASE_NAME}] coefficient validation L2RE = {coeff_l2re:.3e}")
    print(f"[{CASE_NAME}] observation RMSE (clean) = {obs_rmse_clean:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        t_plot = 0.5 * T_MAX
        with torch.no_grad():
            xt_plot = grid_state_slice(t_plot)
            state_true = exact_state(xt_plot).reshape(GRID_N, GRID_N)
            state_pred = joint_model(xt_plot)[:, 0:1].reshape(GRID_N, GRID_N)
            state_err = (state_pred - state_true).abs()

            xy_plot = grid_xy_points(GRID_N)
            coeff_true = exact_coefficient(xy_plot).reshape(GRID_N, GRID_N)
            coeff_pred = joint_model.coefficient(xy_plot).reshape(GRID_N, GRID_N)
            coeff_err = (coeff_pred - coeff_true).abs()

        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        titles = ["Exact", "Model", "|Error|"]
        rows = [
            (f"state u @ t={t_plot:.2f}", [state_true, state_pred, state_err]),
            ("coefficient a", [coeff_true, coeff_pred, coeff_err]),
        ]
        for row_idx, (label, arrays) in enumerate(rows):
            for ax, data, title in zip(axes[row_idx], arrays, titles):
                im = ax.imshow(
                    data.T.detach().cpu().numpy(),
                    origin="lower",
                    extent=[0.0, 1.0, 0.0, 1.0],
                )
                ax.set_title(f"{label} {title}")
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "heat_inverse_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
