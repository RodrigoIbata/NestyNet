# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
from typing import Callable, Sequence

import torch

import nestynet

StreamMode = tuple[float, int, int]


def manufactured_ns_fields(
    xt: torch.Tensor,
    *,
    stream_modes: Sequence[StreamMode],
    stream_decay_rate: float,
    pressure_amp: float,
    pressure_mode_x: int,
    pressure_mode_y: int,
    pressure_decay_rate: float,
) -> torch.Tensor:
    x = xt[:, 0:1]
    y = xt[:, 1:2]
    t = xt[:, 2:3]
    decay_uv = torch.exp(-float(stream_decay_rate) * t)
    decay_p = torch.exp(-float(pressure_decay_rate) * t)

    u = torch.zeros_like(x)
    v = torch.zeros_like(x)
    for amplitude, mode_x, mode_y in stream_modes:
        u = u + (
            float(amplitude)
            * float(mode_y)
            * math.pi
            * torch.sin(float(mode_x) * math.pi * x)
            * torch.cos(float(mode_y) * math.pi * y)
        )
        v = v - (
            float(amplitude)
            * float(mode_x)
            * math.pi
            * torch.cos(float(mode_x) * math.pi * x)
            * torch.sin(float(mode_y) * math.pi * y)
        )
    u = decay_uv * u
    v = decay_uv * v
    p = (
        float(pressure_amp)
        * decay_p
        * torch.cos(float(pressure_mode_x) * math.pi * x)
        * torch.cos(float(pressure_mode_y) * math.pi * y)
    )
    return torch.cat([u, v, p], dim=1)


def _shift_axis(xt: torch.Tensor, axis: int, delta: float) -> torch.Tensor:
    out = xt.clone()
    out[:, axis] = out[:, axis] + float(delta)
    return out


def fd_ns_operator(
    model_fn: Callable[[torch.Tensor], torch.Tensor],
    xt: torch.Tensor,
    *,
    nu: float,
    fd_eps_x: float,
    fd_eps_y: float,
    fd_eps_t: float,
) -> torch.Tensor:
    uvp0 = model_fn(xt)
    xp = _shift_axis(xt, 0, +fd_eps_x)
    xm = _shift_axis(xt, 0, -fd_eps_x)
    yp = _shift_axis(xt, 1, +fd_eps_y)
    ym = _shift_axis(xt, 1, -fd_eps_y)
    tp = _shift_axis(xt, 2, +fd_eps_t)
    tm = _shift_axis(xt, 2, -fd_eps_t)

    uvp_xp = model_fn(xp)
    uvp_xm = model_fn(xm)
    uvp_yp = model_fn(yp)
    uvp_ym = model_fn(ym)
    uvp_tp = model_fn(tp)
    uvp_tm = model_fn(tm)

    duvp_dx = (uvp_xp - uvp_xm) / (2.0 * fd_eps_x)
    duvp_dy = (uvp_yp - uvp_ym) / (2.0 * fd_eps_y)
    duvp_dt = (uvp_tp - uvp_tm) / (2.0 * fd_eps_t)
    d2uvp_dx2 = (uvp_xp - 2.0 * uvp0 + uvp_xm) / (fd_eps_x ** 2)
    d2uvp_dy2 = (uvp_yp - 2.0 * uvp0 + uvp_ym) / (fd_eps_y ** 2)

    u = uvp0[:, 0:1]
    v = uvp0[:, 1:2]
    u_x = duvp_dx[:, 0:1]
    v_x = duvp_dx[:, 1:2]
    p_x = duvp_dx[:, 2:3]
    u_y = duvp_dy[:, 0:1]
    v_y = duvp_dy[:, 1:2]
    p_y = duvp_dy[:, 2:3]
    u_t = duvp_dt[:, 0:1]
    v_t = duvp_dt[:, 1:2]
    u_xx = d2uvp_dx2[:, 0:1]
    v_xx = d2uvp_dx2[:, 1:2]
    u_yy = d2uvp_dy2[:, 0:1]
    v_yy = d2uvp_dy2[:, 1:2]

    r_u = u_t + u * u_x + v * u_y + p_x - float(nu) * (u_xx + u_yy)
    r_v = v_t + u * v_x + v * v_y + p_y - float(nu) * (v_xx + v_yy)
    r_div = u_x + v_y
    return torch.cat([r_u, r_v, r_div], dim=1)


class NS2DAutogradProvider(nestynet.adaptors.AutogradAdaptor):
    def __init__(
        self,
        net,
        *,
        sample_xt: Callable[..., torch.Tensor],
        sample_boundary_xt: Callable[..., torch.Tensor],
        sample_ic_xt: Callable[..., torch.Tensor],
        exact_solution: Callable[[torch.Tensor], torch.Tensor],
        pde_residual: Callable[[Callable[[torch.Tensor], torch.Tensor], torch.Tensor], torch.Tensor],
        n_collocation: int,
        n_bc: int,
        n_ic: int,
        pde_weight: float,
        bc_weight: float,
        ic_weight: float,
        dtype: torch.dtype,
    ):
        super().__init__(net)
        self.sample_xt = sample_xt
        self.sample_boundary_xt = sample_boundary_xt
        self.sample_ic_xt = sample_ic_xt
        self.exact_solution = exact_solution
        self.pde_residual = pde_residual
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
        self._x = self.sample_xt(self.n_collocation, device=device, dtype=self.dtype)
        self._xbc = self.sample_boundary_xt(self.n_bc, device=device, dtype=self.dtype) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        self._xic = self.sample_ic_xt(self.n_ic, device=device, dtype=self.dtype) if self.ic_weight > 0.0 and self.n_ic > 0 else None

    def _residual_vector(self, model_fn, x, xbc, xic):
        parts = [self.pde_weight * self.pde_residual(model_fn, x).reshape(-1)]
        if xbc is not None and self.bc_weight > 0.0:
            target_bc = self.exact_solution(xbc)[:, :2]
            pred_bc = model_fn(xbc)[:, :2]
            parts.append(self.bc_weight * (target_bc - pred_bc).reshape(-1))
        if xic is not None and self.ic_weight > 0.0:
            parts.append(self.ic_weight * (self.exact_solution(xic) - model_fn(xic)).reshape(-1))
        return torch.cat(parts)

    def build_cache(self, data=None, **kw):
        r = self._residual_vector(self.model, self._x, self._xbc, self._xic)
        return {
            "x": self._x,
            "y": torch.zeros(1, 1, device=self._x.device, dtype=self._x.dtype),
            "xbc": self._xbc,
            "xic": self._xic,
            "r": r,
            "n_pde": int(3 * self._x.size(0)),
            "n_bc": int(0 if self._xbc is None else 2 * self._xbc.size(0)),
            "n_ic": int(0 if self._xic is None else 3 * self._xic.size(0)),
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
