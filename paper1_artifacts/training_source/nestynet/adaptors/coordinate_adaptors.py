# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Coordinate map adaptor.

This is a generalization of :class:`~nestynet.adaptors.data_transforms.InputTransformAdaptor`:

* Supports **non-elementwise** coordinate transforms
* Supports **dimension changes** (Nx -> Nz)
* Provides chain-rule correct *input* derivatives (grad / grad_grad) in the
  original x-coordinates.

Parameter-space operators (JVP/VJP/Jacobian/dense/diag) are unchanged because
the coordinate map depends only on the inputs.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import Tensor

try:
    from nestynet.optimizer.gauss_newton_ops import LAProvider
except Exception:
    from nestynet.adaptors.stacking_adaptors import LAProvider  # type: ignore

from nestynet.coords.maps import CoordinateMap


class CoordinateMapAdaptor(torch.nn.Module, LAProvider):
    """Wrap a residual-oriented provider and feed it z = φ(x).

    The wrapped provider is expected to be a *residual-oriented* LAProvider-like
    object (e.g. SegmentedAdaptor / DualSegmentedAdaptor) exposing at least:
        build_cache, residuals, residuals_lm, jvp, vjp

    Notes
    -----
    * This adaptor does **not** change parameter-space operators; it only
      transforms the inputs seen by the provider.
    * It *does* change the semantics of input-derivative helpers (grad,
      grad_grad) to return derivatives w.r.t. the **original** x.
    """

    def __init__(self, provider: torch.nn.Module, coord_map: CoordinateMap, *, preserve_owner: bool = True):
        super().__init__()
        self.provider = provider
        self.coord_map = coord_map
        self.preserve_owner = bool(preserve_owner)
        self.uses_dataloader = True

        for need in ("jvp", "vjp", "jacobian"):
            if not hasattr(self.provider, need) or not callable(getattr(self.provider, need)):
                raise TypeError("CoordinateMapAdaptor expects a residual-oriented provider (SegmentedAdaptor/DualSegmentedAdaptor).")

    # ---- parameter façade ---------------------------------------------------
    def num_parameters(self):
        return self.provider.num_parameters()

    def named_parameters(self, *a, **k):
        yield from self.provider.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        yield from self.provider.named_buffers(*a, **k)

    @property
    def model(self):
        return self.provider

    # ---- x -> z ------------------------------------------------------------
    def _z(self, x: Tensor) -> Tensor:
        z = self.coord_map.forward(x)
        if z.ndim != 2:
            raise ValueError("CoordinateMapAdaptor: coord_map.forward must return shape (B,Nz)")
        return z

    def forward(self, x: Tensor) -> Tensor:
        return self.provider(self._z(x))

    def build_cache(self, data, **kw) -> Dict[str, Any]:
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("CoordinateMapAdaptor.build_cache expects (x,y) or (x,y,y_sigma)")
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        z = self._z(x)
        base_cache = self.provider.build_cache((z, y, y_sigma), **kw)
        return dict(
            provider=base_cache,
            x=z,
            x_raw=x,
            y=y,
            y_sigma=y_sigma,
            O=base_cache.get("O", 1),
            S=base_cache.get("S", 1),
            Pseg=base_cache.get("Pseg", self.num_parameters()),
            SegmentedModel=base_cache.get("SegmentedModel", False),
        )

    def residuals(self, cache, data=None, track_grad: bool = False):
        if data is None:
            return self.provider.residuals(cache["provider"], None, track_grad=track_grad)
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        with torch.set_grad_enabled(track_grad):
            z = self._z(x)
            c = self.provider.build_cache((z, y, y_sigma))
            return self.provider.residuals(c, (z, y, y_sigma), track_grad=track_grad)

    def residuals_lm(self, _p, model_fn, data, track_grad: bool = False):
        x, y = data[0], data[1]
        with torch.set_grad_enabled(track_grad):
            f = model_fn(self._z(x))
            r = y - f
        return r if track_grad else r.detach()

    # ---------- pass-through linear refinement with x -> z ----------
    def linear_refinement(self, residual_modules, device, lam_LM, *args, **kw):
        lf = getattr(self.provider, "linear_refinement", None)
        if not callable(lf):
            return None, None

        class _RMProxy:
            def __init__(self, rm, zfn):
                self._rm = rm
                self._zfn = zfn
                self.dataloader = rm.dataloader

            def get_data_batch(self, batch, device):
                out = self._rm.get_data_batch(batch, device)
                if len(out) == 2:
                    x, y = out
                    return self._zfn(x), y
                x, y, y_sigma = out[0], out[1], out[2]
                return self._zfn(x), y, y_sigma

        proxied = [_RMProxy(rm, self._z) for rm in residual_modules]
        return lf(proxied, device, lam_LM, *args, **kw)

    # ---- parameter-space ops (unchanged; caches already carry z) -----------
    def jvp(self, cache, v: Tensor, out_dim=None):
        return self.provider.jvp(cache["provider"], v, out_dim)

    def vjp(self, cache, w: Tensor, out_dim=None):
        return self.provider.vjp(cache["provider"], w, out_dim)

    def jacobian(self, cache, out_dim=None):
        return self.provider.jacobian(cache["provider"], out_dim)

    def dense(self, cache, out_dim=None):
        return self.provider.dense(cache["provider"], out_dim)

    def diag(self, cache, out_dim=None):
        return self.provider.diag(cache["provider"], out_dim)

    # ---- input derivatives (original x units) ------------------------------
    @torch.no_grad()
    def grad(self, cache_or_x, out_dim: Optional[int] = None):
        # Need ∇_x f. Provider sees z = φ(x).
        if isinstance(cache_or_x, dict):
            c = cache_or_x
            x = c.get("x_raw", c["x"])
            z = c["x"]
            pc = c["provider"]
            if hasattr(self.provider, "grad"):
                gz = self.provider.grad(pc, out_dim=None)
            else:
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim() == 1:
                    f = f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                G = []
                for k, o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, retain_graph=(k < len(outs) - 1))[0]
                    G.append(g.unsqueeze(1))
                gz = torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)
        else:
            x = cache_or_x
            z = self._z(x)
            if hasattr(self.provider, "grad"):
                gz = self.provider.grad(z, out_dim=None)
            else:
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim() == 1:
                    f = f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                G = []
                for k, o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, retain_graph=(k < len(outs) - 1))[0]
                    G.append(g.unsqueeze(1))
                gz = torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)

        if gz.dim() == 2:
            gz = gz.unsqueeze(1)
        J = self.coord_map.jacobian(x)  # (B,Nz,Nx)
        gx = torch.einsum("bon,bnx->box", gz, J)
        return gx[:, out_dim] if out_dim is not None else gx

    def grad_grad(self, cache_or_x, out_dim: Optional[int] = None):
        # H_x f = Jᵀ H_z f J + Σ_k (∂f/∂z_k) H_x(z_k)
        if isinstance(cache_or_x, dict):
            c = cache_or_x
            x = c.get("x_raw", c["x"])
            z = c["x"]
            pc = c["provider"]
            if hasattr(self.provider, "grad_grad") and hasattr(self.provider, "grad"):
                Hz = self.provider.grad_grad(pc, out_dim=None)
                gz = self.provider.grad(pc, out_dim=None)
            else:
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim() == 1:
                    f = f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                H_list = []
                G_list = []
                for k, o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, create_graph=True, retain_graph=(k < len(outs) - 1))[0]
                    G_list.append(g.unsqueeze(1))
                    rows = []
                    for j in range(z_req.shape[1]):
                        Hj = torch.autograd.grad(g[:, j].sum(), z_req, retain_graph=True)[0]
                        rows.append(Hj.unsqueeze(-2))
                    H = torch.cat(rows, dim=-2)
                    H_list.append(H.unsqueeze(1))
                Hz = torch.cat(H_list, dim=1) if out_dim is None else H_list[0]
                gz = torch.cat(G_list, dim=1) if out_dim is None else G_list[0]
        else:
            x = cache_or_x
            z = self._z(x)
            if hasattr(self.provider, "grad_grad") and hasattr(self.provider, "grad"):
                Hz = self.provider.grad_grad(z, out_dim=None)
                gz = self.provider.grad(z, out_dim=None)
            else:
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim() == 1:
                    f = f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                H_list = []
                G_list = []
                for k, o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, create_graph=True, retain_graph=(k < len(outs) - 1))[0]
                    G_list.append(g.unsqueeze(1))
                    rows = []
                    for j in range(z_req.shape[1]):
                        Hj = torch.autograd.grad(g[:, j].sum(), z_req, retain_graph=True)[0]
                        rows.append(Hj.unsqueeze(-2))
                    H = torch.cat(rows, dim=-2)
                    H_list.append(H.unsqueeze(1))
                Hz = torch.cat(H_list, dim=1) if out_dim is None else H_list[0]
                gz = torch.cat(G_list, dim=1) if out_dim is None else G_list[0]

        if gz.dim() == 2:
            gz = gz.unsqueeze(1)
        if Hz.dim() == 3:
            Hz = Hz.unsqueeze(1)

        J = self.coord_map.jacobian(x)  # (B,Nz,Nx)
        term1 = torch.einsum("bni,bonm,bmj->boij", J, Hz, J)

        # map-weighted Hessian term; accept w shape (B,O,Nz)
        Hmap = self.coord_map.weighted_hessian(x, gz)
        if Hmap.ndim == 3:
            Hmap = Hmap.unsqueeze(1)
        Hx = term1 + Hmap
        return Hx[:, out_dim] if out_dim is not None else Hx

    # ---- plumbing -----------------------------------------------------------
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        for blk in self.provider.blocks(block_size=block_size, shuffle=shuffle):
            if self.preserve_owner:
                yield blk
            else:
                b = dict(blk)
                b["owner"] = id(self)
                yield b

    def pre_block(self, p_vec: Tensor, **kw):
        self.provider.pre_block(p_vec, **kw)

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)


# Backward-compatible name (matches earlier design notes)
GeneralInputMapAdaptor = CoordinateMapAdaptor
