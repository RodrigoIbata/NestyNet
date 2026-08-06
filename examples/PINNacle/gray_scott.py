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
from torch.utils.data import DataLoader, TensorDataset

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
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "GS"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_GS_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_GS_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


NUM_SEGMENTS = env_int("PINNACLE_GS_NUM_SEGMENTS", 10)
MODEL_SCALE = env_float("PINNACLE_GS_MODEL_SCALE", 0.1)
D_U = env_float("PINNACLE_GS_D_U", 0.002)
D_V = env_float("PINNACLE_GS_D_V", 0.001)
FEED = env_float("PINNACLE_GS_FEED", 0.04)
KILL = env_float("PINNACLE_GS_KILL", 0.06)
T_MAX = env_float("PINNACLE_GS_T_MAX", 1.0)
U_BASE = env_float("PINNACLE_GS_U_BASE", 1.0)
U_AMP = env_float("PINNACLE_GS_U_AMP", 0.20)
V_AMP = env_float("PINNACLE_GS_V_AMP", 0.12)
U_MODE_X = env_int("PINNACLE_GS_U_MODE_X", 1)
U_MODE_Y = env_int("PINNACLE_GS_U_MODE_Y", 1)
V_MODE_X = env_int("PINNACLE_GS_V_MODE_X", 2)
V_MODE_Y = env_int("PINNACLE_GS_V_MODE_Y", 1)
N_COLLOCATION = env_int("PINNACLE_GS_COLL", 768)
N_BC = env_int("PINNACLE_GS_N_BC", 384)
N_IC = env_int("PINNACLE_GS_N_IC", 384)
PDE_WEIGHT = env_float("PINNACLE_GS_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_GS_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_GS_IC_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_GS_EPOCHS", 100)
PRINT_EVERY = env_int("PINNACLE_GS_PRINT_EVERY", 10)
WARMUP_EPOCHS = env_int("PINNACLE_GS_WARMUP_EPOCHS", 60)
WARMUP_GRID_N = env_int("PINNACLE_GS_WARMUP_GRID_N", 18)
FD_EPS_X = env_float("PINNACLE_GS_FD_EPS_X", 1e-2)
FD_EPS_Y = env_float("PINNACLE_GS_FD_EPS_Y", 1e-2)
FD_EPS_T = env_float("PINNACLE_GS_FD_EPS_T", 1e-2)
N_VAL = env_int("PINNACLE_GS_N_VAL", 2048)
GRID_N = env_int("PINNACLE_GS_GRID_N", 96)
SUMMARY_PATH = EXAMPLE_DIR / "gray_scott_summary.json"


def eigenvalue(mode_x: int, mode_y: int) -> float:
    return float((mode_x * mode_x + mode_y * mode_y) * (math.pi ** 2))


LAMBDA_U = eigenvalue(U_MODE_X, U_MODE_Y)
LAMBDA_V = eigenvalue(V_MODE_X, V_MODE_Y)


def sine_mode(xt: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xt[:, 0:1]
    y = xt[:, 1:2]
    return torch.sin(float(mode_x) * math.pi * x) * torch.sin(float(mode_y) * math.pi * y)


def u_component(xt: torch.Tensor) -> torch.Tensor:
    t = xt[:, 2:3]
    return U_BASE + U_AMP * torch.exp(-(D_U * LAMBDA_U) * t) * sine_mode(xt, U_MODE_X, U_MODE_Y)


def v_component(xt: torch.Tensor) -> torch.Tensor:
    t = xt[:, 2:3]
    return V_AMP * torch.exp(-(D_V * LAMBDA_V) * t) * sine_mode(xt, V_MODE_X, V_MODE_Y)


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    return torch.cat([u_component(xt), v_component(xt)], dim=1)


def source_term(xt: torch.Tensor) -> torch.Tensor:
    u = u_component(xt)
    v = v_component(xt)
    s_u = u * (v * v) - FEED * (1.0 - u)
    s_v = -u * (v * v) + (FEED + KILL) * v
    return torch.cat([s_u, s_v], dim=1)


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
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


def _shift_axis(xt: torch.Tensor, axis: int, delta: float) -> torch.Tensor:
    out = xt.clone()
    out[:, axis] = out[:, axis] + float(delta)
    return out


def fd_pde_residual(model_fn, xt: torch.Tensor) -> torch.Tensor:
    uv0 = model_fn(xt)

    xp = _shift_axis(xt, 0, +FD_EPS_X)
    xm = _shift_axis(xt, 0, -FD_EPS_X)
    yp = _shift_axis(xt, 1, +FD_EPS_Y)
    ym = _shift_axis(xt, 1, -FD_EPS_Y)
    tp = _shift_axis(xt, 2, +FD_EPS_T)
    tm = _shift_axis(xt, 2, -FD_EPS_T)

    uv_xp = model_fn(xp)
    uv_xm = model_fn(xm)
    uv_yp = model_fn(yp)
    uv_ym = model_fn(ym)
    uv_tp = model_fn(tp)
    uv_tm = model_fn(tm)

    duv_dt = (uv_tp - uv_tm) / (2.0 * FD_EPS_T)
    d2uv_dx2 = (uv_xp - 2.0 * uv0 + uv_xm) / (FD_EPS_X ** 2)
    d2uv_dy2 = (uv_yp - 2.0 * uv0 + uv_ym) / (FD_EPS_Y ** 2)

    u = uv0[:, 0:1]
    v = uv0[:, 1:2]
    u_t = duv_dt[:, 0:1]
    v_t = duv_dt[:, 1:2]
    lap_u = d2uv_dx2[:, 0:1] + d2uv_dy2[:, 0:1]
    lap_v = d2uv_dx2[:, 1:2] + d2uv_dy2[:, 1:2]

    src = source_term(xt)
    r_u = u_t - D_U * lap_u + u * (v * v) - FEED * (1.0 - u) - src[:, 0:1]
    r_v = v_t - D_V * lap_v - u * (v * v) + (FEED + KILL) * v - src[:, 1:2]
    return torch.cat([r_u, r_v], dim=1)


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    2,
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


class GrayScottAutogradProvider(nestynet.adaptors.AutogradAdaptor):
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
        parts = [self.pde_weight * fd_pde_residual(model_fn, x).reshape(-1)]
        if xbc is not None and self.bc_weight > 0.0:
            parts.append(self.bc_weight * (exact_solution(xbc) - model_fn(xbc)).reshape(-1))
        if xic is not None and self.ic_weight > 0.0:
            parts.append(self.ic_weight * (exact_solution(xic) - model_fn(xic)).reshape(-1))
        return torch.cat(parts)

    def build_cache(self, data=None, **kw):
        r = self._residual_vector(self.model, self._x, self._xbc, self._xic)
        return {
            "x": self._x,
            "y": torch.zeros(1, 1, device=self._x.device, dtype=self._x.dtype),
            "xbc": self._xbc,
            "xic": self._xic,
            "r": r,
            "n_pde": int(2 * self._x.size(0)),
            "n_bc": int(0 if self._xbc is None else 2 * self._xbc.size(0)),
            "n_ic": int(0 if self._xic is None else 2 * self._xic.size(0)),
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
        R = res_flat(p_base).numel()
        cols = [J_cols[k].reshape(R, -1) for k, _ in self.model.named_parameters()]
        J = torch.cat(cols, dim=1)
        return (J.T @ J).unsqueeze(0)

    def diag(self, cache, out_dim=None):
        return self.dense(cache, out_dim=out_dim)[0].diagonal()


def gs_factory(_optim):
    provider = GrayScottAutogradProvider(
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
    x = torch.linspace(0.0, 1.0, WARMUP_GRID_N, device=device, dtype=dtype)
    y = torch.linspace(0.0, 1.0, WARMUP_GRID_N, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    T = torch.zeros_like(X)
    xt = torch.stack([X.reshape(-1), Y.reshape(-1), T.reshape(-1)], dim=1)
    yt = exact_solution(xt)
    warm_loader = DataLoader(TensorDataset(xt, yt), batch_size=xt.size(0), shuffle=False)
    warm_adapt = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(NUM_SEGMENTS, device=device),
    )
    warm_adapt.skip_jac_sanity = True
    return nestynet.optimizer.ResidualsModule(providers=[warm_adapt], dataloader=warm_loader, device=device)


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

    cfg = LMConfig(
        verbose=False,
        iter_info=PRINT_EVERY,
        LM_strategy="direct_solve",
        max_iter=MAX_EPOCHS,
        chisq_tol=1e-12,
    )
    optim = Predictive_LM_Optimizer(params, [gs_factory], cfg=cfg)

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
        pred = seg_adapt.forward(x_val)
        true = exact_solution(x_val)
        val_l2re = relative_l2_error(pred, true)
        val_rmse = rmse(pred, true)
        val_l2re_u = relative_l2_error(pred[:, 0:1], true[:, 0:1])
        val_l2re_v = relative_l2_error(pred[:, 1:2], true[:, 1:2])

        x_bc = sample_boundary_xt(max(256, N_BC), device=device, dtype=dtype)
        bc_rmse = rmse(seg_adapt.forward(x_bc), exact_solution(x_bc))

        x_ic = sample_ic_xt(max(256, N_IC), device=device, dtype=dtype)
        ic_rmse = rmse(seg_adapt.forward(x_ic), exact_solution(x_ic))

        x_res = sample_xt(max(512, N_VAL // 2), device=device, dtype=dtype)
        r_val = fd_pde_residual(lambda X: seg_adapt.forward(X), x_res)
        res_stats = residual_summary(r_val)

        time_slices = [0.0, 0.25 * T_MAX, 0.50 * T_MAX, T_MAX]
        l2re_by_time: dict[str, dict[str, float]] = {}
        rmse_by_time: dict[str, dict[str, float]] = {}
        for t_snap in time_slices:
            xt_slice = grid_slice(t_snap)
            pred_slice = seg_adapt.forward(xt_slice)
            true_slice = exact_solution(xt_slice)
            key = f"{t_snap:.2f}"
            l2re_by_time[key] = {
                "joint": relative_l2_error(pred_slice, true_slice),
                "u": relative_l2_error(pred_slice[:, 0:1], true_slice[:, 0:1]),
                "v": relative_l2_error(pred_slice[:, 1:2], true_slice[:, 1:2]),
            }
            rmse_by_time[key] = {
                "joint": rmse(pred_slice, true_slice),
                "u": rmse(pred_slice[:, 0:1], true_slice[:, 0:1]),
                "v": rmse(pred_slice[:, 1:2], true_slice[:, 1:2]),
            }

    mean_l2re = float(sum(m["joint"] for m in l2re_by_time.values()) / max(1, len(l2re_by_time)))

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_gray_scott",
        "device": str(device),
        "seed": env_int("PINNACLE_GS_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "d_u": D_U,
            "d_v": D_V,
            "feed": FEED,
            "kill": KILL,
            "t_max": T_MAX,
            "u_base": U_BASE,
            "u_amp": U_AMP,
            "v_amp": V_AMP,
            "u_mode": [U_MODE_X, U_MODE_Y],
            "v_mode": [V_MODE_X, V_MODE_Y],
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "warmup_epochs": WARMUP_EPOCHS,
            "warmup_grid_n": WARMUP_GRID_N,
            "epochs": MAX_EPOCHS,
            "fd_eps_x": FD_EPS_X,
            "fd_eps_y": FD_EPS_Y,
            "fd_eps_t": FD_EPS_T,
        },
        "metrics": {
            "mean_l2re_slices": mean_l2re,
            "validation_l2re": val_l2re,
            "validation_l2re_u": val_l2re_u,
            "validation_l2re_v": val_l2re_v,
            "validation_rmse": val_rmse,
            "boundary_rmse": bc_rmse,
            "initial_rmse": ic_rmse,
            "l2re_by_time": l2re_by_time,
            "rmse_by_time": rmse_by_time,
            "residual": res_stats,
            "warmup_final_loss": None if warmup_loss is None else float(warmup_loss),
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] mean slice L2RE = {mean_l2re:.3e}")
    print(f"[{CASE_NAME}] boundary RMSE = {bc_rmse:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        t_plot = 0.50 * T_MAX
        with torch.no_grad():
            xt_plot = grid_slice(t_plot)
            pred = seg_adapt.forward(xt_plot).reshape(GRID_N, GRID_N, 2)
            true = exact_solution(xt_plot).reshape(GRID_N, GRID_N, 2)
            err = (pred - true).abs()

        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        titles = ["Exact", "Model", "|Error|"]
        components = ["u", "v"]
        for row, comp_idx in enumerate((0, 1)):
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
        out_path = EXAMPLE_DIR / "gray_scott_fields.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
