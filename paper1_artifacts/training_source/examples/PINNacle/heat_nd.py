# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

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
from geometry import sample_unit_ball, sample_unit_sphere
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "HNd"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

prng_global = initialize_environment(seed=env_int("PINNACLE_HEAT_ND_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


DIM = env_int("PINNACLE_HEAT_ND_DIM", 5)
NUM_SEGMENTS = env_int("PINNACLE_HEAT_ND_NUM_SEGMENTS", 32)
MODEL_SCALE = env_float("PINNACLE_HEAT_ND_MODEL_SCALE", 0.1)
T_MAX = env_float("PINNACLE_HEAT_ND_T_MAX", 1.0)
N_COLLOCATION = env_int("PINNACLE_HEAT_ND_COLL", 4096)
N_BC = env_int("PINNACLE_HEAT_ND_N_BC", 1024)
N_IC = env_int("PINNACLE_HEAT_ND_N_IC", 1024)
PDE_WEIGHT = env_float("PINNACLE_HEAT_ND_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_HEAT_ND_BC_WEIGHT", 20.0)
IC_WEIGHT = env_float("PINNACLE_HEAT_ND_IC_WEIGHT", 20.0)
OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_HEAT_ND_OPT_SCHEDULE",
    os.environ.get("PINNACLE_HEAT_ND_OPT_SCHEDULE", "lm"),
    {"lm", "adam", "adam_lm", "adam_compare"},
)
LM_EPOCHS = env_int("PINNACLE_HEAT_ND_LM_EPOCHS", env_int("PINNACLE_HEAT_ND_EPOCHS", 300))
ADAM_EPOCHS = env_int("PINNACLE_HEAT_ND_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_HEAT_ND_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_HEAT_ND_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_HEAT_ND_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_HEAT_ND_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_HEAT_ND_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_HEAT_ND_N_VAL", 4096)
STATIC_POINTS = env_bool("PINNACLE_HEAT_ND_STATIC_POINTS", False)
ADAM_ADAPTIVE_MODE = os.environ.get("PINNACLE_HEAT_ND_ADAM_ADAPTIVE_MODE", "none").strip().lower()
if ADAM_ADAPTIVE_MODE not in {"none", "lra", "ntk"}:
    raise ValueError(
        "Unsupported PINNACLE_HEAT_ND_ADAM_ADAPTIVE_MODE="
        f"{ADAM_ADAPTIVE_MODE!r}; expected 'none', 'lra', or 'ntk'."
    )
ADAM_ADAPTIVE_ALPHA = env_float("PINNACLE_HEAT_ND_ADAM_ADAPTIVE_ALPHA", 0.1)
ADAM_ADAPTIVE_EVERY = env_int("PINNACLE_HEAT_ND_ADAM_ADAPTIVE_EVERY", 50)
LM_ADAPTIVE_MODE = os.environ.get("PINNACLE_HEAT_ND_LM_ADAPTIVE_MODE", "none").strip().lower()
if LM_ADAPTIVE_MODE not in {"none", "lra", "ntk"}:
    raise ValueError(
        "Unsupported PINNACLE_HEAT_ND_LM_ADAPTIVE_MODE="
        f"{LM_ADAPTIVE_MODE!r}; expected 'none', 'lra', or 'ntk'."
    )
LM_ADAPTIVE_ALPHA = env_float("PINNACLE_HEAT_ND_LM_ADAPTIVE_ALPHA", 0.1)
LOAD_PATH_RAW = os.environ.get("PINNACLE_HEAT_ND_LOAD_PATH", "").strip()
SAVE_PATH_RAW = os.environ.get("PINNACLE_HEAT_ND_SAVE_PATH", "").strip()
LOAD_PATH = Path(LOAD_PATH_RAW).expanduser().resolve() if LOAD_PATH_RAW else None
SAVE_PATH = Path(SAVE_PATH_RAW).expanduser().resolve() if SAVE_PATH_RAW else None
SUMMARY_PATH = EXAMPLE_DIR / "heat_nd_summary.json"


def spatial_norm_sq(xt: torch.Tensor) -> torch.Tensor:
    return xt[:, :DIM].pow(2).sum(dim=1, keepdim=True)


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    return torch.exp(0.5 * spatial_norm_sq(xt) + xt[:, DIM : DIM + 1])


def forcing_term(xt: torch.Tensor) -> torch.Tensor:
    x2 = spatial_norm_sq(xt)
    return -(x2 / float(DIM)) * torch.exp(0.5 * x2 + xt[:, DIM : DIM + 1])


def initial_condition(x_ic: torch.Tensor) -> torch.Tensor:
    return exact_solution(x_ic)


def boundary_flux(xt_bc: torch.Tensor) -> torch.Tensor:
    # On the unit sphere, n = x and grad(u) = x * exp(||x||^2 / 2 + t), so grad(u)·n = u.
    return exact_solution(xt_bc)


def sample_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_unit_ball(int(n), dim=DIM, device=device, dtype=dtype)
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def sample_spatial_boundary_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_unit_sphere(int(n), dim=DIM, device=device, dtype=dtype)
    t = T_MAX * torch.rand(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def sample_ic_xt(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = sample_unit_ball(int(n), dim=DIM, device=device, dtype=dtype)
    t = torch.zeros(int(n), 1, device=device, dtype=dtype)
    return torch.cat([x, t], dim=1)


def boundary_normals(xt_bc: torch.Tensor) -> torch.Tensor:
    normals = torch.zeros(xt_bc.size(0), 1, DIM + 1, device=xt_bc.device, dtype=xt_bc.dtype)
    normals[..., :DIM] = xt_bc[:, :DIM].unsqueeze(1)
    return normals


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    DIM + 1,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)
seg_adapt = nestynet.adaptors.SegmentedAdaptor(
    model,
    segments=torch.arange(NUM_SEGMENTS, device=device),
)
if LOAD_PATH is not None:
    state = torch.load(LOAD_PATH, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    load_result = model.load_state_dict(state, strict=False)
    allowed_missing = {"base_model.c_fit", "G_Model.c_fit"}
    missing = set(getattr(load_result, "missing_keys", ()))
    unexpected = set(getattr(load_result, "unexpected_keys", ()))
    if unexpected or not missing.issubset(allowed_missing):
        raise RuntimeError(
            "HeatND checkpoint load mismatch: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


class HeatNDProvider(nestynet.adaptors.TimePDESegmentedAdaptor):
    def __init__(self, kernel, *, n_flux_bc: int, n_ic_points: int, flux_weight: float, **kw):
        super().__init__(kernel, time_axis=DIM, n_bc=0, bc_weight=0.0, **kw)
        self.n_flux_bc = int(n_flux_bc)
        self.n_ic_points = int(n_ic_points)
        self.flux_weight = float(flux_weight)
        self._xbc_flux = None
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        if (not STATIC_POINTS) or self._x is None:
            self._x = sample_xt(self.n_collocation, device=device, dtype=self.dtype)
        if self.flux_weight > 0.0 and self.n_flux_bc > 0:
            if (not STATIC_POINTS) or self._xbc_flux is None:
                self._xbc_flux = sample_spatial_boundary_xt(self.n_flux_bc, device=device, dtype=self.dtype)
        else:
            self._xbc_flux = None
        if self.ic_weight > 0.0 and self.n_ic_points > 0:
            if (not STATIC_POINTS) or self._xic is None:
                self._xic = sample_ic_xt(self.n_ic_points, device=device, dtype=self.dtype)
        else:
            self._xic = None

    def pde_residual(self, x, mc):
        grad = self.base_model.grad(x)
        H = self.base_model.grad_grad(x)
        u_t = grad[:, :, DIM]
        idx = torch.arange(DIM, device=x.device)
        lap = H[:, :, idx, idx].sum(dim=-1)
        return (lap / float(DIM)) + forcing_term(x) - u_t

    def ic_target(self, x_ic):
        return initial_condition(x_ic)

    def _grad_vjp(self, mc, W, out_dim=None):
        fn = getattr(self.base_model, "grad_analytic_vjp_from_cache", None)
        if not callable(fn):
            raise RuntimeError("HeatND provider requires grad_analytic_vjp_from_cache for spherical Neumann BCs.")
        return fn(mc, W, out_dim=out_dim)

    def _grad_jvp(self, mc, v, out_dim=None):
        fn = getattr(self.base_model, "grad_analytic_jvp_from_cache", None)
        if not callable(fn):
            raise RuntimeError("HeatND provider requires grad_analytic_jvp_from_cache for spherical Neumann BCs.")
        return fn(mc, v, out_dim=out_dim)

    @staticmethod
    def _canon_value_rows(J: torch.Tensor, B: int, O: int) -> torch.Tensor:
        if J.ndim == 2 and J.shape[0] == B:
            return J.unsqueeze(1)
        if J.ndim == 3 and J.shape[:2] == (B, O):
            return J
        raise RuntimeError(f"Unexpected value-row Jacobian shape {tuple(J.shape)} for B={B}, O={O}.")

    @staticmethod
    def _canon_grad_rows(J: torch.Tensor, B: int, O: int, Nx: int) -> torch.Tensor:
        if J.ndim == 3 and J.shape[:2] == (B, Nx):
            return J.unsqueeze(1)
        if J.ndim == 4 and J.shape[:3] == (B, O, Nx):
            return J
        raise RuntimeError(
            f"Unexpected gradient-row Jacobian shape {tuple(J.shape)} for B={B}, O={O}, Nx={Nx}."
        )

    def _find_kernel_hook(self, name: str):
        for obj in (getattr(self.Kern, "target", None), getattr(self.Kern, "base", None)):
            fn = getattr(obj, name, None)
            if callable(fn):
                return fn
        return None

    def _pde_trace_projection(self, x: torch.Tensor) -> torch.Tensor:
        B = int(x.shape[0])
        Nx = int(x.shape[1])
        proj = torch.zeros(B, 1, Nx, Nx, device=x.device, dtype=x.dtype)
        idx = torch.arange(DIM, device=x.device)
        proj[:, 0, idx, idx] = 1.0 / float(DIM)
        return proj

    def _pde_trace_cache(self, mc: dict) -> dict:
        mc_proj = dict(mc)
        mc_proj["trace_projection"] = self._pde_trace_projection(mc["x"])
        return mc_proj

    def _value_rows(self, mc, out_dim=None) -> torch.Tensor:
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(mc["O"])

        fn = self._find_kernel_hook("analytic_jacobian_from_cache")
        if callable(fn):
            return self._canon_value_rows(fn(mc, out_dim=out_dim), B, O)

        jac_fn = self._find_kernel_hook("jacobian")
        if callable(jac_fn):
            try:
                J = jac_fn(mc, out_dim=out_dim)
            except TypeError:
                J = jac_fn(mc)
                if out_dim is not None and J.ndim == 3:
                    o = int(out_dim)
                    J = J[:, o:o + 1, :]
            return self._canon_value_rows(J, B, O)

        raise NotImplementedError("HeatND provider requires value-row Jacobian assembly.")

    def _grad_rows(self, mc, out_dim=None) -> torch.Tensor:
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(mc["O"])
        Nx = int(self._Nx())

        fn = self._find_kernel_hook("grad_analytic_jacobian_from_cache")
        if callable(fn):
            return self._canon_grad_rows(fn(mc, out_dim=out_dim), B, O, Nx)

        grad_jac_fn = self._find_kernel_hook("grad_analytic_jacobian")
        if callable(grad_jac_fn):
            seg = mc.get("segments", None)
            x = mc["x"]
            try:
                J = grad_jac_fn(x, segments=seg)
            except TypeError:
                J = grad_jac_fn(x, seg) if seg is not None else grad_jac_fn(x)
            if out_dim is not None and J.ndim == 4:
                o = int(out_dim)
                J = J[:, o:o + 1, :, :]
            return self._canon_grad_rows(J, B, O, Nx)

        raise NotImplementedError("HeatND provider requires gradient-row Jacobian assembly.")

    def _trace_rows(self, mc, out_dim=None) -> torch.Tensor:
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(mc["O"])

        fn = self._find_kernel_hook("_projected_trace_row_jacobian_from_cache")
        if callable(fn):
            return self._canon_value_rows(fn(self._pde_trace_cache(mc), out_dim=out_dim), B, O)

        raise NotImplementedError("HeatND provider requires projected-trace row assembly.")

    @staticmethod
    def _canon_value_jvp(value: torch.Tensor, B: int, O: int, ny: int) -> torch.Tensor:
        if value.ndim == 1 and value.numel() == B * O:
            out = value.view(B * O, 1)
        elif value.ndim == 2:
            if value.shape == (B, O):
                out = value.reshape(B * O, 1)
            elif value.shape == (B, ny) and O == 1:
                out = value.reshape(B * O, ny)
            elif value.shape == (B * O, ny):
                out = value
            elif value.shape == (B * O, 1):
                out = value
            else:
                raise RuntimeError(f"Unexpected value JVP shape {tuple(value.shape)} for B={B}, O={O}, ny={ny}.")
        elif value.ndim == 3 and value.shape[:2] == (B, O):
            out = value.reshape(B * O, value.shape[-1])
        else:
            raise RuntimeError(f"Unexpected value JVP shape {tuple(value.shape)} for B={B}, O={O}, ny={ny}.")

        if out.shape[-1] == 1 and ny > 1:
            return out.expand(out.shape[0], ny)
        if out.shape[-1] != ny:
            raise RuntimeError(f"Value JVP RHS mismatch: got {out.shape[-1]} columns, need {ny}.")
        return out.contiguous()

    @staticmethod
    def _canon_grad_jvp(value: torch.Tensor, B: int, O: int, Nx: int, ny: int) -> torch.Tensor:
        if value.ndim == 2 and value.shape == (B, Nx):
            out = value.unsqueeze(1).unsqueeze(-1)
        elif value.ndim == 3:
            if value.shape == (B, Nx, ny):
                out = value.unsqueeze(1)
            elif value.shape[:3] == (B, O, Nx):
                out = value.unsqueeze(-1)
            else:
                raise RuntimeError(
                    f"Unexpected gradient JVP shape {tuple(value.shape)} for B={B}, O={O}, Nx={Nx}, ny={ny}."
                )
        elif value.ndim == 4 and value.shape[:3] == (B, O, Nx):
            out = value
        else:
            raise RuntimeError(
                f"Unexpected gradient JVP shape {tuple(value.shape)} for B={B}, O={O}, Nx={Nx}, ny={ny}."
            )

        if out.shape[-1] == 1 and ny > 1:
            out = out.expand(B, O, Nx, ny)
        elif out.shape[-1] != ny:
            raise RuntimeError(f"Gradient JVP RHS mismatch: got {out.shape[-1]} columns, need {ny}.")
        return out.contiguous()

    def _exact_row_jacobian(self, cache, out_dim=None) -> torch.Tensor:
        mc = cache["model_cache_pde"]
        B = int(mc["x"].shape[0])
        O = 1 if out_dim is not None else int(cache["O"])

        J_trace = self._trace_rows(mc, out_dim=out_dim)
        J_grad = self._grad_rows(mc, out_dim=out_dim)
        rows = self.pde_weight * (J_trace - J_grad[:, :, self.time_axis, :]).reshape(B * O, -1)

        if cache["n_bc"] > 0 and self.flux_weight != 0.0:
            bc_cache = cache["model_cache_bc"]
            J_bc_grad = self._grad_rows(bc_cache["mc"], out_dim=out_dim)
            normals = bc_cache["normals"]
            if out_dim is None and normals.size(1) == 1 and O > 1:
                normals = normals.expand(normals.size(0), O, normals.size(-1))
            rows_bc = torch.einsum("boip,boi->bop", J_bc_grad, normals)
            rows = torch.cat([rows, self.flux_weight * rows_bc.reshape(-1, rows.shape[1])], dim=0)

        if cache["n_ic"] > 0 and self.ic_weight != 0.0:
            J_ic = self._value_rows(cache["model_cache_ic"], out_dim=out_dim)
            rows = torch.cat([rows, -self.ic_weight * J_ic.reshape(-1, rows.shape[1])], dim=0)

        return rows.contiguous()

    def build_cache(self, data=None, segments=None, **kw):
        x = self._x
        mc_pde = self._get_model_cache(x, segments=segments)
        r_pde = self.pde_residual(x, mc_pde)
        y_pde = torch.zeros(x.size(0), mc_pde["O"], device=x.device, dtype=x.dtype)

        r_terms = [self.pde_weight * r_pde.reshape(-1)]
        bc_cache = None
        n_bc = 0
        if self._xbc_flux is not None and self.flux_weight > 0.0:
            xbc = self._xbc_flux
            ybc = torch.zeros(xbc.size(0), mc_pde["O"], device=xbc.device, dtype=xbc.dtype)
            mc_bc = self._get_model_cache(xbc, segments=segments, y=ybc)
            try:
                grad_bc = self.base_model.grad_from_cache(mc_bc)
            except Exception:
                grad_bc = self.base_model.grad(xbc)
            normals = boundary_normals(xbc)
            flux = (grad_bc * normals).sum(dim=-1)
            r_bc = flux - boundary_flux(xbc)
            r_terms.append(self.flux_weight * r_bc.reshape(-1))
            bc_cache = {"xbc": xbc, "mc": mc_bc, "normals": normals, "O": mc_bc["O"]}
            n_bc = int(r_bc.numel())

        if self._xic is not None and self.ic_weight > 0.0:
            xic = self._xic
            yic = self.ic_target(xic)
            mc_ic = self._get_model_cache(xic, segments=segments, y=yic)
            u_ic = self.Kern.forward(xic)
            r_ic = yic - u_ic
            r_terms.append(self.ic_weight * r_ic.reshape(-1))
            n_ic = int(r_ic.numel())
        else:
            mc_ic = None
            n_ic = 0

        return {
            "x": x,
            "y": y_pde,
            "model_cache_pde": mc_pde,
            "model_cache_bc": bc_cache,
            "model_cache_ic": mc_ic,
            "r": torch.cat(r_terms),
            "S": mc_pde["S"],
            "Pseg": mc_pde["Pseg"],
            "O": mc_pde["O"],
            "n_pde": int(r_pde.numel()),
            "n_bc": n_bc,
            "n_ic": n_ic,
            "SegmentedModel": True,
            "_xic": self._xic,
        }

    def vjp(self, cache, w, out_dim=None, **kw):
        if w is None:
            P = int(self.num_parameters())
            return torch.zeros(1, P, device=cache["x"].device, dtype=cache["x"].dtype)

        n_pde = int(cache["n_pde"])
        n_bc = int(cache["n_bc"])
        n_ic = int(cache["n_ic"])
        flat = w.reshape(-1)
        total = n_pde + n_bc + n_ic
        if flat.numel() != total:
            raise RuntimeError(
                f"HeatND vjp: unexpected weight length {flat.numel()} "
                f"(expected {total}; n_pde={n_pde}, n_bc={n_bc}, n_ic={n_ic})."
            )

        pos = 0
        g = 0
        if n_pde > 0:
            mc_pde = cache["model_cache_pde"]
            w_pde = flat[pos : pos + n_pde].view(mc_pde["x"].size(0), cache["O"])
            g = g + self.pde_weight * self.Kern.tr_vjp(self._pde_trace_cache(mc_pde), w_pde, out_dim)
            W = torch.zeros(
                w_pde.size(0),
                w_pde.size(1),
                self._Nx(),
                device=w_pde.device,
                dtype=w_pde.dtype,
            )
            W[..., self.time_axis] = -self.pde_weight * w_pde
            g = g + self._grad_vjp(mc_pde, W, out_dim=out_dim)
            pos += n_pde
        if n_bc > 0 and self.flux_weight != 0.0:
            bc_cache = cache["model_cache_bc"]
            w_bc = flat[pos : pos + n_bc].view(bc_cache["xbc"].size(0), bc_cache["O"])
            g = g + self.flux_weight * self._grad_vjp(
                bc_cache["mc"],
                bc_cache["normals"] * w_bc.unsqueeze(-1),
                out_dim,
            )
            pos += n_bc
        if n_ic > 0 and self.ic_weight != 0.0:
            w_ic = flat[pos : pos + n_ic].view(cache["_xic"].size(0), cache["O"])
            g = g - self.ic_weight * self.Kern._get("analytic_vjp_from_cache")(cache["model_cache_ic"], w_ic, out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        ny = int(v.shape[1]) if (isinstance(v, torch.Tensor) and v.ndim == 2) else 1
        O = 1 if out_dim is not None else int(cache["O"])
        mc_pde = cache["model_cache_pde"]
        j_trace = self._canon_value_jvp(self.Kern.tr_jvp(self._pde_trace_cache(mc_pde), v, out_dim), mc_pde["x"].size(0), O, ny)
        G_pde = self._canon_grad_jvp(self._grad_jvp(mc_pde, v, out_dim), mc_pde["x"].size(0), O, self._Nx(), ny)
        j_t = G_pde[:, :, self.time_axis, :].reshape(-1, ny)
        j = self.pde_weight * (j_trace - j_t)

        parts = [j]
        if cache["n_bc"] > 0 and self.flux_weight != 0.0:
            bc_cache = cache["model_cache_bc"]
            G = self._canon_grad_jvp(
                self._grad_jvp(bc_cache["mc"], v, out_dim),
                bc_cache["xbc"].size(0),
                O,
                self._Nx(),
                ny,
            )
            normals = bc_cache["normals"]
            if out_dim is None and normals.size(1) == 1 and O > 1:
                normals = normals.expand(normals.size(0), O, normals.size(-1))
            j_bc = torch.einsum("boiy,boi->boy", G, normals).reshape(-1, ny)
            parts.append(self.flux_weight * j_bc)

        if cache["n_ic"] > 0 and self.ic_weight != 0.0:
            j_ic_raw = self.Kern._get("analytic_jvp_from_cache")(cache["model_cache_ic"], v, out_dim)
            j_ic = -self.ic_weight * self._canon_value_jvp(j_ic_raw, cache["_xic"].size(0), O, ny)
            parts.append(j_ic)

        return torch.cat(parts, dim=0)

    def diag(self, cache, out_dim=None, **kw):
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
            return (rows * rows).sum(dim=0).contiguous()
        except NotImplementedError:
            return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
            return rows.t().matmul(rows).contiguous()
        except NotImplementedError:
            return self._dense_by_jvp(cache, out_dim)


class HeatNDGroupedProvider:
    def __init__(self, base_provider: HeatNDProvider, group_name: str, epoch_state: dict[str, int | None]):
        self.base_provider = base_provider
        self.group_name = str(group_name)
        self._epoch_state = epoch_state
        self.base_model = base_provider.base_model
        self.model = getattr(base_provider, "model", None)
        self.Kern = base_provider.Kern
        self.uses_dataloader = bool(getattr(base_provider, "uses_dataloader", False))
        self.skip_jac_sanity = True
        self._params_relocated_to_owner = bool(getattr(base_provider, "_params_relocated_to_owner", False))

    def __getattr__(self, name):
        return getattr(self.base_provider, name)

    def parameters(self, *args, **kwargs):
        return self.base_provider.parameters(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        return self.base_provider.named_parameters(*args, **kwargs)

    def base_models(self):
        return [self.base_model]

    def requests_primary(self, bm):
        fn = getattr(self.base_provider, "requests_primary", None)
        return bool(fn(bm)) if callable(fn) else False

    def output_major(self, bm):
        fn = getattr(self.base_provider, "output_major", None)
        return bool(fn(bm)) if callable(fn) else False

    def num_parameters(self):
        return int(self.base_provider.num_parameters())

    def _param_device(self):
        return self.base_provider._param_device()

    def prepare_epoch(self, epoch: int, *, device):
        if self._epoch_state.get("epoch", None) != int(epoch):
            self.base_provider.prepare_epoch(epoch, device=device)
            self._epoch_state["epoch"] = int(epoch)

    def pre_block(self, *args, **kwargs):
        fn = getattr(self.base_provider, "pre_block", None)
        if callable(fn):
            return fn(*args, **kwargs)
        return None

    def blocks(self, *args, **kwargs):
        for blk in self.base_provider.blocks(*args, **kwargs):
            if isinstance(blk, dict):
                out = dict(blk)
                out["owner"] = id(self)
                yield out
                continue
            yield {
                "segments": getattr(blk, "segments", None),
                "global_map": getattr(blk, "global_map", None),
                "analytic_map": getattr(blk, "analytic_map", None),
                "dimension_map": getattr(blk, "dimension_map", None),
                "param_mask": getattr(blk, "param_mask", None),
                "linear_mask": getattr(blk, "linear_mask", None),
                "owner": id(self),
                "weight": float(getattr(blk, "weight", 1.0) or 1.0),
            }

    def _group_bounds(self, cache: dict[str, torch.Tensor | int | None]) -> tuple[int, int]:
        n_pde = int(cache.get("n_pde", 0) or 0)
        n_bc = int(cache.get("n_bc", 0) or 0)
        n_ic = int(cache.get("n_ic", 0) or 0)
        if self.group_name == "pde":
            return 0, n_pde
        if self.group_name == "bc":
            return n_pde, n_pde + n_bc
        if self.group_name == "ic":
            start = n_pde + n_bc
            return start, start + n_ic
        raise ValueError(f"Unsupported HeatND group {self.group_name!r}.")

    @staticmethod
    def _slice_rows(tensor: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        if tensor.ndim == 0:
            return tensor
        return tensor[start:stop]

    def build_cache(self, data=None, segments=None, **kw):
        cache = dict(self.base_provider.build_cache(data, segments=segments, **kw))
        start, stop = self._group_bounds(cache)
        cache["group_name"] = self.group_name
        cache["group_start"] = int(start)
        cache["group_stop"] = int(stop)
        cache["group_n_rows"] = int(max(0, stop - start))
        cache["r_group"] = self._slice_rows(cache["r"], start, stop)
        return cache

    def residuals(self, cache, data=None, track_grad=False):
        r = cache["r_group"]
        return r if track_grad else r.detach()

    def residuals_lm(self, _p_unused, _model_unused, data, track_grad=False):
        cache = self.build_cache(data)
        return self.residuals(cache, data, track_grad=track_grad)

    def _apply_row_weight(self, cache, values: torch.Tensor) -> torch.Tensor:
        w_rows = cache.get("row_weight", None)
        w_alpha = cache.get("row_weight_scalar", None)
        if w_rows is not None:
            if values.ndim > 1 and w_rows.ndim == 1:
                return w_rows.unsqueeze(-1) * values
            return w_rows * values
        if w_alpha is not None:
            return float(w_alpha) * values
        return values

    def _exact_row_jacobian(self, cache, out_dim=None) -> torch.Tensor:
        rows = self.base_provider._exact_row_jacobian(cache, out_dim=out_dim)
        start = int(cache["group_start"])
        stop = int(cache["group_stop"])
        return rows[start:stop].contiguous()

    def vjp(self, cache, w, out_dim=None, **kw):
        flat = w.reshape(-1)
        start = int(cache["group_start"])
        stop = int(cache["group_stop"])
        total = int(cache["r"].numel())
        full = torch.zeros(total, device=flat.device, dtype=flat.dtype)
        full[start:stop] = flat
        return self.base_provider.vjp(cache, full, out_dim=out_dim, **kw)

    def jvp(self, cache, v, out_dim=None, **kw):
        full = self.base_provider.jvp(cache, v, out_dim=out_dim, **kw)
        return self._slice_rows(full, int(cache["group_start"]), int(cache["group_stop"]))

    def _diag_by_jvp(self, cache, out_dim=None):
        p_total = int(self.num_parameters())
        dev = self._param_device()
        dtype_local = cache["y"].dtype if "y" in cache else torch.float64
        d = torch.empty(p_total, device=dev, dtype=dtype_local)
        v = torch.zeros(p_total, device=dev, dtype=dtype_local)
        for p_idx in range(p_total):
            v.zero_()
            v[p_idx] = 1.0
            jv = self.jvp(cache, v, out_dim=out_dim).reshape(-1)
            weighted = self._apply_row_weight(cache, jv)
            d[p_idx] = (jv * weighted).sum()
        return d

    def _dense_by_jvp(self, cache, out_dim=None):
        p_total = int(self.num_parameters())
        dev = self._param_device()
        dtype_local = cache["y"].dtype if "y" in cache else torch.float64
        h = torch.empty(p_total, p_total, device=dev, dtype=dtype_local)
        v = torch.zeros(p_total, device=dev, dtype=dtype_local)
        for p_idx in range(p_total):
            v.zero_()
            v[p_idx] = 1.0
            jv = self.jvp(cache, v, out_dim=out_dim)
            weighted = self._apply_row_weight(cache, jv)
            h[:, p_idx] = self.vjp(cache, weighted, out_dim=out_dim).reshape(-1)
        return h

    def diag(self, cache, out_dim=None, **kw):
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
        except NotImplementedError:
            return self._diag_by_jvp(cache, out_dim=out_dim)
        weighted = self._apply_row_weight(cache, rows)
        return (rows * weighted).sum(dim=0).contiguous()

    def dense(self, cache, out_dim=None, **kw):
        try:
            rows = self._exact_row_jacobian(cache, out_dim=out_dim)
        except NotImplementedError:
            return self._dense_by_jvp(cache, out_dim=out_dim)
        weighted = self._apply_row_weight(cache, rows)
        return rows.t().matmul(weighted).contiguous()


def _heat_group_losses_from_cache(cache: dict[str, torch.Tensor | int]) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    pos = 0
    n_pde = int(cache.get("n_pde", 0) or 0)
    if n_pde > 0:
        losses["pde"] = cache["r"][pos : pos + n_pde].square().mean()
        pos += n_pde
    n_bc = int(cache.get("n_bc", 0) or 0)
    if n_bc > 0:
        losses["bc"] = cache["r"][pos : pos + n_bc].square().mean()
        pos += n_bc
    n_ic = int(cache.get("n_ic", 0) or 0)
    if n_ic > 0:
        losses["ic"] = cache["r"][pos : pos + n_ic].square().mean()
    return losses


def _grad_norm_sq(loss: torch.Tensor, params: list[torch.nn.Parameter], *, retain_graph: bool) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.square().sum().detach().item())
    return max(total, 1e-30)


def _grad_abs_stats(
    loss: torch.Tensor, params: list[torch.nn.Parameter], *, retain_graph: bool
) -> tuple[float, float]:
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    max_abs = 0.0
    sum_abs = 0.0
    count = 0
    for grad in grads:
        if grad is None:
            continue
        g_abs = grad.detach().abs()
        max_abs = max(max_abs, float(g_abs.max().item()))
        sum_abs += float(g_abs.sum().item())
        count += int(g_abs.numel())
    mean_abs = sum_abs / max(count, 1)
    return max(max_abs, 1e-30), max(mean_abs, 1e-30)


def update_adaptive_weights(
    *,
    losses: dict[str, torch.Tensor],
    weights: dict[str, float],
    params: list[torch.nn.Parameter],
) -> dict[str, float]:
    if ADAM_ADAPTIVE_MODE == "none" or len(losses) <= 1:
        return dict(weights)

    updated = dict(weights)
    if ADAM_ADAPTIVE_MODE == "lra":
        pde_max, _ = _grad_abs_stats(losses["pde"], params, retain_graph=True)
        for key in ("bc", "ic"):
            if key not in losses:
                continue
            _, mean_abs = _grad_abs_stats(losses[key], params, retain_graph=True)
            lam_hat = pde_max / mean_abs
            updated[key] = (1.0 - ADAM_ADAPTIVE_ALPHA) * updated[key] + ADAM_ADAPTIVE_ALPHA * lam_hat
        return updated

    constraint_keys = [key for key in ("bc", "ic") if key in losses]
    constraint_loss = sum(losses[key] for key in constraint_keys)
    grad_r = _grad_norm_sq(losses["pde"], params, retain_graph=True)
    grad_b = _grad_norm_sq(constraint_loss, params, retain_graph=True)
    updated["pde"] = (grad_r + grad_b) / grad_r
    constraint_weight = (grad_r + grad_b) / grad_b
    for key in constraint_keys:
        updated[key] = constraint_weight
    return updated


def _make_heat_group_providers() -> tuple[HeatNDProvider, dict[str, HeatNDGroupedProvider]]:
    shared_epoch_state: dict[str, int | None] = {"epoch": None}
    shared_provider = HeatNDProvider(
        seg_adapt,
        n_flux_bc=N_BC,
        n_ic_points=N_IC,
        n_collocation=N_COLLOCATION,
        pde_weight=1.0,
        flux_weight=1.0 if N_BC > 0 else 0.0,
        ic_weight=1.0 if N_IC > 0 else 0.0,
        dtype=dtype,
    ).to(device)
    providers = {
        "pde": HeatNDGroupedProvider(shared_provider, "pde", shared_epoch_state),
        "bc": HeatNDGroupedProvider(shared_provider, "bc", shared_epoch_state),
        "ic": HeatNDGroupedProvider(shared_provider, "ic", shared_epoch_state),
    }
    return shared_provider, providers


def _heat_group_provider_state(opt) -> dict[str, object]:
    state = getattr(opt, "_heat_nd_group_provider_state", None)
    if state is not None:
        return state
    shared_provider, providers = _make_heat_group_providers()
    state = {"shared_provider": shared_provider, "providers": providers}
    setattr(opt, "_heat_nd_group_provider_state", state)
    return state


def _heat_group_module_factory(group_name: str, role: str, base_weight: float):
    def _factory(opt):
        state = _heat_group_provider_state(opt)
        provider = state["providers"][group_name]
        rm = nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=None,
            device=device,
            weight=float(base_weight),
        )
        rm.adaptive_role = str(role)
        rm.adaptive_label = str(group_name)
        rm.adaptive_base_weight = float(base_weight)
        rm.adaptive_weight = 1.0
        return rm

    return _factory


def heat_lm_factories():
    if LM_ADAPTIVE_MODE == "none":
        return [heat_factory]

    factories = [_heat_group_module_factory("pde", "pde", PDE_WEIGHT)]
    if N_BC > 0 and BC_WEIGHT != 0.0:
        factories.append(_heat_group_module_factory("bc", "constraint", BC_WEIGHT))
    if N_IC > 0 and IC_WEIGHT != 0.0:
        factories.append(_heat_group_module_factory("ic", "constraint", IC_WEIGHT))
    return factories


def run_heat_adam_phase(
    params,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    print_every: int,
    log_prefix: str,
    optimizer_state: dict | None = None,
    epoch_offset: int = 0,
    return_optimizer_state: bool = False,
    initial_weights: dict[str, float] | None = None,
):
    if int(epochs) <= 0:
        if return_optimizer_state:
            return None, 0.0, None, dict(initial_weights or {})
        return None, 0.0, dict(initial_weights or {})

    shared_provider, _ = _make_heat_group_providers()
    optimizer = torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    if optimizer_state is not None:
        optimizer.load_state_dict(copy.deepcopy(optimizer_state))

    if initial_weights is not None:
        weights = dict(initial_weights)
    else:
        weights = {"pde": float(PDE_WEIGHT)}
        if N_BC > 0 and BC_WEIGHT != 0.0:
            weights["bc"] = float(BC_WEIGHT)
        if N_IC > 0 and IC_WEIGHT != 0.0:
            weights["ic"] = float(IC_WEIGHT)

    last_loss: float | None = None
    t0 = time.perf_counter()
    for phase_epoch in range(int(epochs)):
        epoch = int(epoch_offset) + phase_epoch
        optimizer.zero_grad(set_to_none=True)
        shared_provider.prepare_epoch(epoch, device=device)
        cache = shared_provider.build_cache((None, None))
        losses = _heat_group_losses_from_cache(cache)
        if phase_epoch % max(1, int(ADAM_ADAPTIVE_EVERY)) == 0:
            weights = update_adaptive_weights(losses=losses, weights=weights, params=params)
        total_loss = sum(float(weights[key]) * losses[key] for key in losses)
        total_loss.backward()
        optimizer.step()
        last_loss = float(total_loss.detach().item())
        if phase_epoch % max(1, int(print_every)) == 0:
            weights_str = ", ".join(f"{key}={weights[key]:.2e}" for key in sorted(weights))
            print(f"[{log_prefix}] {epoch:5d}  loss = {last_loss:.3e}  weights: {weights_str}")
    elapsed = time.perf_counter() - t0
    if return_optimizer_state:
        return last_loss, elapsed, copy.deepcopy(optimizer.state_dict()), dict(weights)
    return last_loss, elapsed, dict(weights)


def heat_factory(_optim):
    provider = HeatNDProvider(
        seg_adapt,
        n_flux_bc=N_BC,
        n_ic_points=N_IC,
        n_collocation=N_COLLOCATION,
        pde_weight=PDE_WEIGHT,
        flux_weight=BC_WEIGHT,
        ic_weight=IC_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def evaluate_metrics(
    *,
    x_val: torch.Tensor,
    xt_ic: torch.Tensor,
    xt_bc: torch.Tensor,
) -> dict[str, float | dict[str, float]]:
    with torch.no_grad():
        u_pred = seg_adapt.forward(x_val)
        u_true = exact_solution(x_val)
        val_l2re = relative_l2_error(u_pred, u_true)
        val_rmse = rmse(u_pred, u_true)

        grad_val = model.base_model.grad(x_val)
        H_val = model.base_model.grad_grad(x_val)
        idx = torch.arange(DIM, device=device)
        r_val = (H_val[:, :, idx, idx].sum(dim=-1) / float(DIM)) + forcing_term(x_val) - grad_val[:, :, DIM]
        res_stats = residual_summary(r_val)

        ic_rmse = rmse(seg_adapt.forward(xt_ic), initial_condition(xt_ic))

        normals = boundary_normals(xt_bc)
        grad_bc = model.base_model.grad(xt_bc)
        flux_pred = (grad_bc * normals).sum(dim=-1)
        bc_rmse = rmse(flux_pred, boundary_flux(xt_bc))

    return {
        "validation_l2re": val_l2re,
        "validation_rmse": val_rmse,
        "ic_rmse": ic_rmse,
        "bc_rmse": bc_rmse,
        "residual": res_stats,
    }


def main() -> int:
    params = list(model.parameters())
    t0 = time.perf_counter()
    residual_module = heat_factory(None)
    x_val = sample_xt(N_VAL, device=device, dtype=dtype)
    xt_ic = sample_ic_xt(max(256, N_IC), device=device, dtype=dtype)
    xt_bc = sample_spatial_boundary_xt(max(256, N_BC), device=device, dtype=dtype)

    adam_final_loss = None
    adam_stage_metrics = None
    adam_continue_loss = None
    adam_continue_metrics = None
    adam_prefix_optimizer_state = None
    adam_adaptive_weights: dict[str, float] | None = None
    protocol = None
    if OPT_SCHEDULE in {"adam", "adam_lm", "adam_compare"}:
        if ADAM_ADAPTIVE_MODE != "none":
            adam_run = run_heat_adam_phase(
                params,
                epochs=ADAM_EPOCHS,
                lr=ADAM_LR,
                weight_decay=ADAM_WEIGHT_DECAY,
                print_every=ADAM_PRINT_EVERY,
                log_prefix=f"{CASE_NAME} Adam",
                return_optimizer_state=(OPT_SCHEDULE == "adam_compare"),
            )
            if OPT_SCHEDULE == "adam_compare":
                adam_final_loss, adam_wall_s, adam_prefix_optimizer_state, adam_adaptive_weights = adam_run
            else:
                adam_final_loss, adam_wall_s, adam_adaptive_weights = adam_run
        else:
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
        adam_stage_metrics = evaluate_metrics(x_val=x_val, xt_ic=xt_ic, xt_bc=xt_bc)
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
            adaptive_group_weights=LM_ADAPTIVE_MODE,
            adaptive_group_alpha=LM_ADAPTIVE_ALPHA,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, heat_lm_factories(), cfg=cfg)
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
        if ADAM_ADAPTIVE_MODE != "none":
            adam_continue_loss, adam_continue_wall_s, adam_adaptive_weights = run_heat_adam_phase(
                params,
                epochs=ADAM_COMPARE_EPOCHS,
                lr=ADAM_LR,
                weight_decay=ADAM_WEIGHT_DECAY,
                print_every=ADAM_PRINT_EVERY,
                log_prefix=f"{CASE_NAME} Adam-Continue",
                optimizer_state=adam_prefix_optimizer_state,
                epoch_offset=ADAM_EPOCHS,
                initial_weights=adam_adaptive_weights,
            )
        else:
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
        adam_continue_metrics = evaluate_metrics(x_val=x_val, xt_ic=xt_ic, xt_bc=xt_bc)

        model.load_state_dict(fork_state)
        restore_rng_state(fork_rng_state)
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy="direct_solve",
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
            adaptive_group_weights=LM_ADAPTIVE_MODE,
            adaptive_group_alpha=LM_ADAPTIVE_ALPHA,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, heat_lm_factories(), cfg=cfg)
        for epoch in range(LM_EPOCHS):
            final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    wall_s = time.perf_counter() - t0
    final_metrics = evaluate_metrics(x_val=x_val, xt_ic=xt_ic, xt_bc=xt_bc)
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
        "fidelity": "official_heat_nd",
        "device": str(device),
        "seed": env_int("PINNACLE_HEAT_ND_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "dimension": DIM,
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "t_max": T_MAX,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "n_ic": N_IC,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "ic_weight": IC_WEIGHT,
            "static_points": STATIC_POINTS,
            "adam_adaptive_mode": ADAM_ADAPTIVE_MODE,
            "adam_adaptive_alpha": ADAM_ADAPTIVE_ALPHA,
            "adam_adaptive_every": ADAM_ADAPTIVE_EVERY,
            "lm_adaptive_mode": LM_ADAPTIVE_MODE,
            "lm_adaptive_alpha": LM_ADAPTIVE_ALPHA,
            "optimizer_schedule": OPT_SCHEDULE,
            "adam_epochs": ADAM_EPOCHS,
            "adam_compare_epochs": ADAM_COMPARE_EPOCHS,
            "adam_lr": ADAM_LR,
            "adam_weight_decay": ADAM_WEIGHT_DECAY,
            "lm_epochs": LM_EPOCHS,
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
    }
    if LOAD_PATH is not None:
        payload["config"]["load_path"] = str(LOAD_PATH)
    if SAVE_PATH is not None:
        payload["config"]["save_path"] = str(SAVE_PATH)
    if protocol is not None:
        payload["protocol"] = protocol
    if adam_adaptive_weights is not None:
        payload["metrics"]["final_adaptive_weights"] = adam_adaptive_weights
    if LM_ADAPTIVE_MODE != "none" and final_loss is not None:
        snapshot = getattr(optim if 'optim' in locals() else None, "state", {}).get("adaptive_group_weights_snapshot", None)
        if snapshot is not None:
            payload["metrics"]["final_lm_adaptive_weights"] = snapshot
    summary_path = write_summary(SUMMARY_PATH, payload)
    if SAVE_PATH is not None:
        SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": payload["config"],
                "metrics": payload["metrics"],
            },
            SAVE_PATH,
        )
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage validation L2RE = {adam_stage_metrics['validation_l2re']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue validation L2RE = {adam_continue_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] validation L2RE = {final_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] ic RMSE = {final_metrics['ic_rmse']:.3e}")
    print(f"[{CASE_NAME}] bc RMSE = {final_metrics['bc_rmse']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    if SAVE_PATH is not None:
        print(f"[{CASE_NAME}] checkpoint = {SAVE_PATH}")
    print(f"[{CASE_NAME}] summary = {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
