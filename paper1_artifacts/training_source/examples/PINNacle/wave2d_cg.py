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
from geometry import (
    l_shape_mask,
    sample_l_shape,
    sample_l_shape_boundary,
)
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "Wave2d-CG"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

SAVE_PLOTS = env_bool("PINNACLE_WAVE2D_CG_PLOTS", True)
if SAVE_PLOTS:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


prng_global = initialize_environment(seed=env_int("PINNACLE_WAVE2D_CG_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


OUTER_BOUNDS = (0.0, 1.0, 0.0, 1.0)
CUTOUT_BOUNDS = (0.5, 1.0, 0.5, 1.0)
MODE1_X = env_int("PINNACLE_WAVE2D_CG_MODE1_X", 2)
MODE1_Y = env_int("PINNACLE_WAVE2D_CG_MODE1_Y", 2)
MODE2_X = env_int("PINNACLE_WAVE2D_CG_MODE2_X", 6)
MODE2_Y = env_int("PINNACLE_WAVE2D_CG_MODE2_Y", 4)
MODE2_AMP = env_float("PINNACLE_WAVE2D_CG_MODE2_AMP", 0.25)
NUM_SEGMENTS = env_int("PINNACLE_WAVE2D_CG_NUM_SEGMENTS", 24)
MODEL_SCALE = env_float("PINNACLE_WAVE2D_CG_MODEL_SCALE", 0.1)
WAVE_SPEED = env_float("PINNACLE_WAVE2D_CG_SPEED", 1.0)
T_MAX = env_float("PINNACLE_WAVE2D_CG_T_MAX", 1.0)
N_COLLOCATION = env_int("PINNACLE_WAVE2D_CG_COLL", 4096)
N_BC = env_int("PINNACLE_WAVE2D_CG_N_BC", 768)
N_IC = env_int("PINNACLE_WAVE2D_CG_N_IC", 768)
N_IV = env_int("PINNACLE_WAVE2D_CG_N_IV", 768)
PDE_WEIGHT = env_float("PINNACLE_WAVE2D_CG_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_WAVE2D_CG_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_WAVE2D_CG_IC_WEIGHT", 20.0)
IV_WEIGHT = env_float("PINNACLE_WAVE2D_CG_IV_WEIGHT", 20.0)
MAX_EPOCHS = env_int("PINNACLE_WAVE2D_CG_EPOCHS", 400)
PRINT_EVERY = env_int("PINNACLE_WAVE2D_CG_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_WAVE2D_CG_N_VAL", 4096)
GRID_N = env_int("PINNACLE_WAVE2D_CG_GRID_N", 128)
SUMMARY_PATH = EXAMPLE_DIR / "wave2d_cg_summary.json"


def mode_field(xy: torch.Tensor, mode_x: int, mode_y: int) -> torch.Tensor:
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(float(mode_x) * math.pi * x) * torch.sin(float(mode_y) * math.pi * y)


def mode_frequency(mode_x: int, mode_y: int) -> float:
    return float(WAVE_SPEED * math.pi * math.sqrt(mode_x * mode_x + mode_y * mode_y))


OMEGA1 = mode_frequency(MODE1_X, MODE1_Y)
OMEGA2 = mode_frequency(MODE2_X, MODE2_Y)


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    t = xt[:, 2:3]
    term1 = torch.cos(OMEGA1 * t) * mode_field(xt[:, :2], MODE1_X, MODE1_Y)
    term2 = MODE2_AMP * torch.cos(OMEGA2 * t) * mode_field(xt[:, :2], MODE2_X, MODE2_Y)
    return term1 + term2


def initial_displacement(x_ic: torch.Tensor) -> torch.Tensor:
    return mode_field(x_ic[:, :2], MODE1_X, MODE1_Y) + MODE2_AMP * mode_field(
        x_ic[:, :2],
        MODE2_X,
        MODE2_Y,
    )


def initial_velocity(x_iv: torch.Tensor) -> torch.Tensor:
    return torch.zeros(x_iv.size(0), 1, device=x_iv.device, dtype=x_iv.dtype)


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_l_shape(
        int(n),
        outer_bounds=OUTER_BOUNDS,
        cutout_bounds=CUTOUT_BOUNDS,
        device=device,
        dtype=dtype,
    )
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def sample_boundary_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_l_shape_boundary(
        int(n),
        outer_bounds=OUTER_BOUNDS,
        cutout_bounds=CUTOUT_BOUNDS,
        device=device,
        dtype=dtype,
    )
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def grid_slice(t_value: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(OUTER_BOUNDS[0], OUTER_BOUNDS[1], GRID_N, device=device, dtype=dtype)
    y = torch.linspace(OUTER_BOUNDS[2], OUTER_BOUNDS[3], GRID_N, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    mask = l_shape_mask(xy, outer_bounds=OUTER_BOUNDS, cutout_bounds=CUTOUT_BOUNDS)
    t = torch.full((xy.size(0), 1), float(t_value), device=device, dtype=dtype)
    xt = torch.cat([xy, t], dim=1)
    return xt, mask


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


class Wave2DComplexGeometry(nestynet.adaptors.TimePDESegmentedAdaptor):
    def __init__(
        self,
        kernel,
        *,
        c: float,
        n_ic_points: int,
        iv_weight: float,
        n_iv: int,
        time_axis: int = 2,
        **kw,
    ):
        super().__init__(kernel, time_axis=time_axis, **kw)
        self.c = float(c)
        self.n_ic_points = int(n_ic_points)
        self.iv_weight = float(iv_weight)
        self.n_iv = int(n_iv)
        self._xiv = None
        self.skip_jac_sanity = True

    def ic_target(self, x_ic):
        return initial_displacement(x_ic)

    def iv_target(self, x_iv):
        return initial_velocity(x_iv)

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        self._x = sample_xt(self.n_collocation, device=device, dtype=self.dtype)
        self._xbc = sample_boundary_xt(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        if self.ic_weight > 0.0 and self.n_ic_points > 0:
            x_ic = sample_l_shape(
                self.n_ic_points,
                outer_bounds=OUTER_BOUNDS,
                cutout_bounds=CUTOUT_BOUNDS,
                device=device,
                dtype=self.dtype,
            )
            t_ic = torch.zeros(self.n_ic_points, 1, device=device, dtype=self.dtype)
            self._xic = torch.cat([x_ic, t_ic], dim=1)
        else:
            self._xic = None
        if self.iv_weight > 0.0 and self.n_iv > 0:
            x_iv = sample_l_shape(
                self.n_iv,
                outer_bounds=OUTER_BOUNDS,
                cutout_bounds=CUTOUT_BOUNDS,
                device=device,
                dtype=self.dtype,
            )
            t_iv = torch.zeros(self.n_iv, 1, device=device, dtype=self.dtype)
            self._xiv = torch.cat([x_iv, t_iv], dim=1)
        else:
            self._xiv = None

    def pde_residual(self, x, mc):
        H = self.base_model.grad_grad(x)
        u_xx = H[:, :, 0, 0]
        u_yy = H[:, :, 1, 1]
        u_tt = H[:, :, self.time_axis, self.time_axis]
        return u_tt - (self.c ** 2) * (u_xx + u_yy)

    def bc_target(self, x_bc):
        return exact_solution(x_bc)

    def build_cache(self, data=None, segments=None, **kw):
        base = super().build_cache(data, segments, **kw)
        if self.iv_weight > 0.0 and self._xiv is not None:
            x_iv = self._xiv
            y_iv = self.iv_target(x_iv)
            mc_iv = self._get_model_cache(x_iv, segments=segments, y=y_iv)
            try:
                grad_iv = self.base_model.grad_from_cache(mc_iv)
            except Exception:
                grad_iv = self.base_model.grad(x_iv)
            u_t_iv = grad_iv[..., self.time_axis]
            r_iv = u_t_iv - y_iv
            base["r"] = torch.cat([base["r"], self.iv_weight * r_iv.reshape(-1)])
            base["model_cache_iv"] = mc_iv
            base["n_iv"] = int(r_iv.numel())
        else:
            base["model_cache_iv"] = None
            base["n_iv"] = 0
        return base

    def _grad_vjp(self, mc, W, out_dim=None):
        fn = getattr(self.base_model, "grad_analytic_vjp_from_cache", None)
        if not callable(fn):
            raise RuntimeError("Wave2d-CG provider requires grad_analytic_vjp_from_cache for velocity IC.")
        return fn(mc, W, out_dim=out_dim)

    def _grad_jvp(self, mc, v, out_dim=None):
        fn = getattr(self.base_model, "grad_analytic_jvp_from_cache", None)
        if not callable(fn):
            raise RuntimeError("Wave2d-CG provider requires grad_analytic_jvp_from_cache for velocity IC.")
        return fn(mc, v, out_dim=out_dim)

    def vjp(self, cache, w, out_dim=None, **kw):
        Bp, Op, n_pde, Bb, Ob, n_bc = self._pde_bc_counts(cache)
        n_ic = int(cache.get("n_ic", 0))
        n_iv = int(cache.get("n_iv", 0))
        flat = w.reshape(-1)
        n_base = n_pde + n_bc + n_ic
        if flat.numel() not in {n_base, n_base + n_iv}:
            raise RuntimeError(
                f"Wave2d-CG vjp: unexpected weight length {flat.numel()} "
                f"(expected {n_base} or {n_base + n_iv})."
            )
        base_len = n_pde + n_bc
        g = nestynet.adaptors.PDESegmentedAdaptor.vjp(self, cache, flat[:base_len], out_dim=out_dim)
        if n_ic > 0 and self.ic_weight != 0.0:
            w_ic = flat[base_len:n_base].view(cache["_xic"].size(0), cache["O"])
            g = g - self.ic_weight * self.Kern._get("analytic_vjp_from_cache")(cache["model_cache_ic"], w_ic, out_dim)
        if n_iv > 0 and flat.numel() == n_base + n_iv:
            w_iv = flat[n_base:].view(cache["model_cache_iv"]["x"].size(0), cache["O"])
            W = torch.zeros(
                w_iv.size(0),
                w_iv.size(1),
                self._Nx(),
                device=w_iv.device,
                dtype=w_iv.dtype,
            )
            W[..., self.time_axis] = self.iv_weight * w_iv
            g = g + self._grad_vjp(cache["model_cache_iv"], W, out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1
        j = super().jvp(cache, v, out_dim=out_dim)
        n_iv = int(cache.get("n_iv", 0))
        if n_iv == 0 or self.iv_weight == 0.0:
            return j

        G = self._grad_jvp(cache["model_cache_iv"], v, out_dim)
        if G.ndim == 2:
            j_iv = G[:, self.time_axis:self.time_axis + 1]
        else:
            j_iv = G[..., self.time_axis]
            if j_iv.ndim == 1:
                j_iv = j_iv.unsqueeze(-1)
            elif j_iv.ndim > 2:
                j_iv = j_iv.reshape(-1, j_iv.shape[-1])
        if j_iv.shape[-1] == 1 and ny > 1:
            j_iv = j_iv.expand(j_iv.shape[0], ny)
        return torch.cat([j, self.iv_weight * j_iv], dim=0)

    def diag(self, cache, out_dim=None, **kw):
        return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        return self._dense_by_jvp(cache, out_dim)


def wave_factory(_optim):
    provider = Wave2DComplexGeometry(
        seg_adapt,
        c=WAVE_SPEED,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        n_ic_points=N_IC,
        n_iv=N_IV,
        iv_weight=IV_WEIGHT,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def main() -> int:
    cfg = LMConfig(
        verbose=False,
        iter_info=PRINT_EVERY,
        LM_strategy="direct_solve",
        max_iter=MAX_EPOCHS,
        chisq_tol=1e-12,
    )
    params = list(model.parameters())
    t0 = time.perf_counter()
    optim = Predictive_LM_Optimizer(params, [wave_factory], cfg=cfg)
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
        u_pred = seg_adapt.forward(x_val)
        u_true = exact_solution(x_val)
        val_l2re = relative_l2_error(u_pred, u_true)
        val_rmse = rmse(u_pred, u_true)

        H_val = model.base_model.grad_grad(x_val)
        r_val = H_val[:, :, 2, 2] - (WAVE_SPEED ** 2) * (H_val[:, :, 0, 0] + H_val[:, :, 1, 1])
        res_stats = residual_summary(r_val)

        x_ic = sample_l_shape(
            max(256, N_IC),
            outer_bounds=OUTER_BOUNDS,
            cutout_bounds=CUTOUT_BOUNDS,
            device=device,
            dtype=dtype,
        )
        xt_ic = torch.cat([x_ic, torch.zeros(x_ic.size(0), 1, device=device, dtype=dtype)], dim=1)
        u0_rmse = rmse(seg_adapt.forward(xt_ic), initial_displacement(xt_ic))
        grad_ic = model.base_model.grad(xt_ic)
        ut0_rmse = rmse(grad_ic[:, 0:1, 2], initial_velocity(xt_ic))

        xt_bc = sample_boundary_xt(max(256, N_BC), device=device, dtype=dtype)
        bc_rmse = rmse(seg_adapt.forward(xt_bc), exact_solution(xt_bc))

        time_slices = [0.0, 0.25 * T_MAX, 0.50 * T_MAX, 0.75 * T_MAX]
        l2re_by_time: dict[str, float] = {}
        for t_snap in time_slices:
            xt_slice, mask = grid_slice(t_snap)
            pred = seg_adapt.forward(xt_slice)[mask]
            true = exact_solution(xt_slice)[mask]
            l2re_by_time[f"{t_snap:.2f}"] = relative_l2_error(pred, true)

        xt_mid, mask_mid = grid_slice(0.50 * T_MAX)
        xt_late, mask_late = grid_slice(0.75 * T_MAX)
        mid_time_rmse = rmse(seg_adapt.forward(xt_mid)[mask_mid], exact_solution(xt_mid)[mask_mid])
        late_time_rmse = rmse(seg_adapt.forward(xt_late)[mask_late], exact_solution(xt_late)[mask_late])

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "starter_manufactured_wave_l_shaped_geometry_with_velocity_ic",
        "device": str(device),
        "seed": env_int("PINNACLE_WAVE2D_CG_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "wave_speed": WAVE_SPEED,
            "t_max": T_MAX,
            "mode1": [MODE1_X, MODE1_Y],
            "mode2": [MODE2_X, MODE2_Y],
            "mode2_amp": MODE2_AMP,
            "outer_bounds": OUTER_BOUNDS,
            "cutout_bounds": CUTOUT_BOUNDS,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "n_iv": N_IV,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "iv_weight": IV_WEIGHT,
            "epochs": MAX_EPOCHS,
        },
        "metrics": {
            "validation_l2re": val_l2re,
            "validation_rmse": val_rmse,
            "u0_rmse": u0_rmse,
            "ut0_rmse": ut0_rmse,
            "bc_rmse": bc_rmse,
            "mid_time_rmse": mid_time_rmse,
            "late_time_rmse": late_time_rmse,
            "l2re_by_time": l2re_by_time,
            "residual": res_stats,
            "final_loss": None if final_loss is None else float(final_loss),
        },
    }
    summary_path = write_summary(SUMMARY_PATH, payload)
    print(f"[{CASE_NAME}] validation L2RE = {val_l2re:.3e}")
    print(f"[{CASE_NAME}] u0 RMSE = {u0_rmse:.3e}")
    print(f"[{CASE_NAME}] ut0 RMSE = {ut0_rmse:.3e}")
    print(f"[{CASE_NAME}] bc RMSE = {bc_rmse:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {res_stats['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")

    if SAVE_PLOTS:
        with torch.no_grad():
            t_a = 0.25 * T_MAX
            t_b = 0.75 * T_MAX
            xt_a, mask_a = grid_slice(t_a)
            xt_b, mask_b = grid_slice(t_b)
            ua_true = exact_solution(xt_a).reshape(-1)
            ua_pred = seg_adapt.forward(xt_a).reshape(-1)
            ub_true = exact_solution(xt_b).reshape(-1)
            ub_pred = seg_adapt.forward(xt_b).reshape(-1)

        def _masked_image(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            pred_img = torch.full((GRID_N * GRID_N,), float("nan"), device=device, dtype=dtype)
            true_img = torch.full_like(pred_img, float("nan"))
            err_img = torch.full_like(pred_img, float("nan"))
            pred_img[mask] = pred[mask]
            true_img[mask] = true[mask]
            err_img[mask] = (pred - true).abs()[mask]
            return pred_img.view(GRID_N, GRID_N), true_img.view(GRID_N, GRID_N), err_img.view(GRID_N, GRID_N)

        ua_pred_img, ua_true_img, ua_err_img = _masked_image(ua_pred, ua_true, mask_a)
        ub_pred_img, ub_true_img, ub_err_img = _masked_image(ub_pred, ub_true, mask_b)

        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        panels = [
            (ua_true_img.T, f"Exact t={t_a:.2f}"),
            (ua_pred_img.T, f"Model t={t_a:.2f}"),
            (ua_err_img.T, f"|Error| t={t_a:.2f}"),
            (ub_true_img.T, f"Exact t={t_b:.2f}"),
            (ub_pred_img.T, f"Model t={t_b:.2f}"),
            (ub_err_img.T, f"|Error| t={t_b:.2f}"),
        ]
        for ax, (data, title) in zip(axes.reshape(-1), panels):
            im = ax.imshow(
                data.detach().cpu().numpy(),
                origin="lower",
                extent=[OUTER_BOUNDS[0], OUTER_BOUNDS[1], OUTER_BOUNDS[2], OUTER_BOUNDS[3]],
            )
            ax.set_title(title)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, shrink=0.8)
        out_path = EXAMPLE_DIR / "wave2d_cg_slices.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"[{CASE_NAME}] saved {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
