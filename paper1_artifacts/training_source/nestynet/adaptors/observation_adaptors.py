# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Observation (x-aware) residual transforms.

The existing :class:`~nestynet.adaptors.residuals_adaptor.ResidualTransformAdaptor`
supports residual transforms r = g(y, f) that do **not** depend on x.

For many physics / astro applications you often need x-aware residuals, e.g.

* projecting a predicted 3D vector field onto a line-of-sight direction
  defined by the *input coordinates*
* mapping predicted Cartesian coordinates to observed angles

This module provides:

* ``ObservationTransform``: a small protocol for x-aware residual transforms
* ``ObservationTransformAdaptor``: a provider wrapper that applies the transform
  while keeping LM/GN chain rules correct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
from torch import Tensor

try:
    from nestynet.optimizer.gauss_newton_ops import LAProvider
except Exception:
    from nestynet.adaptors.stacking_adaptors import LAProvider  # type: ignore


class ObservationTransform:
    """x-aware residual transform.

Implementations should define:

* ``n_outputs``: number of residual outputs produced per sample
* ``residuals(x, y, f)``: returns r (B, n_outputs)
* ``build_cache(x, y, f)``: optional cache for fast JVP/VJP
* ``jvp(cache, df, out_dim=None)``: dr = (∂r/∂f) df
* ``vjp(cache, w, out_dim=None)``: u  = (∂r/∂f)ᵀ w

Notes
-----
The adaptor passes **df** in forward-semantics (i.e. df = (∂f/∂θ)·v).
"""

    n_outputs: int

    def residuals(self, x: Tensor, y: Tensor, f: Tensor) -> Tensor:
        raise NotImplementedError

    def build_cache(self, x: Tensor, y: Tensor, f: Tensor) -> Dict[str, Any]:
        return {"x": x, "y": y, "f": f}

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        raise NotImplementedError

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        raise NotImplementedError


@dataclass
class LinearProjectionTransform(ObservationTransform):
    """Linear observation model: r = y - P(x) f.

    Parameters
    ----------
    P : callable
        Function ``P(x)`` returning a projection tensor with shape:
            (B, O_out, O_in)
        or a constant Tensor broadcastable to that.
    n_outputs : int
        O_out.
    """

    P: Any
    n_outputs: int
    # A general projection row can mix several provider outputs, so its
    # parameter operators must be assembled in the provider's full space.
    coupled_provider_outputs: bool = field(default=True, init=False)

    def _P(self, x: Tensor) -> Tensor:
        P = self.P(x) if callable(self.P) else self.P
        P = torch.as_tensor(P, device=x.device, dtype=x.dtype)
        if P.ndim == 2:
            # (O_out,O_in) -> (1,O_out,O_in)
            P = P.unsqueeze(0)
        return P

    def build_cache(self, x: Tensor, y: Tensor, f: Tensor) -> Dict[str, Any]:
        P = self._P(x)
        return {"x": x, "y": y, "f": f, "P": P}

    def residuals(self, x: Tensor, y: Tensor, f: Tensor) -> Tensor:
        P = self._P(x)
        Pf = torch.einsum("boi,bi->bo", P, f) if f.ndim == 2 else torch.einsum("boi,bsi->bso", P, f)
        return y - Pf

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        P = cache["P"]
        if out_dim is None:
            # df can be:
            #   (B, O_in)   during ordinary JVP calls
            #   (B, P, O_in) when ObservationTransformAdaptor.jacobian vectorizes
            #                over parameter columns.
            if df.ndim == 2:
                return -torch.einsum("boi,bi->bo", P, df)
            if df.ndim == 3:
                return -torch.einsum("boi,bpi->bpo", P, df)
            raise ValueError(f"LinearProjectionTransform.jvp expected df ndim 2 or 3, got {df.ndim}")
        # single-output row
        if df.ndim == 2:
            return -torch.einsum("bi,bi->b", P[:, out_dim, :], df)
        if df.ndim == 3:
            return -torch.einsum("bi,bpi->bp", P[:, out_dim, :], df)
        raise ValueError(f"LinearProjectionTransform.jvp expected df ndim 2 or 3, got {df.ndim}")

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        P = cache["P"]
        if out_dim is None:
            # u = (∂r/∂f)ᵀ w = (-P)ᵀ w = -Pᵀ w
            return -torch.einsum("boi,bo->bi", P, w)
        return -torch.einsum("bi,b->bi", P[:, out_dim, :], w)


class ObservationTransformAdaptor(torch.nn.Module, LAProvider):
    """Wrap a residual-oriented provider with an x-aware residual transform."""

    def __init__(self, provider: torch.nn.Module, transform: ObservationTransform, *, preserve_owner: bool = True):
        super().__init__()
        self.provider = provider
        self.transform = transform
        self.preserve_owner = bool(preserve_owner)
        self.uses_dataloader = True
        self._provider_n_outputs = self._infer_provider_n_outputs()
        self._force_full_parameter_space = bool(getattr(transform, "coupled_provider_outputs", False))

        for need in ("jvp", "vjp"):
            if not hasattr(self.provider, need) or not callable(getattr(self.provider, need)):
                raise TypeError(f"ObservationTransformAdaptor expects a provider with {need} method")

    def _infer_provider_n_outputs(self) -> Optional[int]:
        bm = getattr(self.provider, "base_model", None)
        if bm is not None and hasattr(bm, "Nout_size"):
            try:
                return int(getattr(bm, "Nout_size"))
            except Exception:
                return None
        if hasattr(self.provider, "O"):
            try:
                return int(getattr(self.provider, "O"))
            except Exception:
                return None
        return None

    # ---- Parameter facade ----
    def num_parameters(self) -> int:
        return self.provider.num_parameters()

    def named_parameters(self, *a, **k):
        yield from self.provider.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        yield from self.provider.named_buffers(*a, **k)

    @property
    def model(self):
        return self.provider

    @property
    def base_model(self):
        return getattr(self.provider, "base_model", None)

    # ---- Forward ----
    def forward(self, x: Tensor) -> Tensor:
        return self.provider(x)

    # ---- Cache ----
    def build_cache(self, data, **kw) -> Dict[str, Any]:
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None

        provider_cache = self.provider.build_cache((x, y, y_sigma), **kw)

        f = provider_cache.get("f", None)
        if f is None:
            f = self.provider(x)

        transform_cache = self.transform.build_cache(x, y, f)
        r = self.transform.residuals(x, y, f)
        provider_O = int(provider_cache.get("O", self._provider_n_outputs or f.shape[-1]))
        transformed_O = int(getattr(self.transform, "n_outputs", r.shape[-1]))
        output_dim_changed = (provider_O != transformed_O)
        force_full = bool(self._force_full_parameter_space)
        needs_full_parameter_space = output_dim_changed or force_full

        return {
            "provider": provider_cache,
            "transform": transform_cache,
            "x": x,
            "y": y,
            "y_sigma": y_sigma,
            "f": f,
            "O": transformed_O,
            # If observation transform changes output count, avoid segmented
            # per-output partitioning and operate in one full parameter block.
            "S": 1 if needs_full_parameter_space else provider_cache.get("S", 1),
            "Pseg": self.num_parameters() if needs_full_parameter_space else provider_cache.get("Pseg", self.num_parameters()),
            "SegmentedModel": False if needs_full_parameter_space else provider_cache.get("SegmentedModel", False),
            "_output_dim_changed": output_dim_changed,
            "_needs_full_parameter_space": needs_full_parameter_space,
        }

    # ---- Residuals ----
    def residuals(self, cache, data=None, *, track_grad: bool = False):
        if cache is not None and cache.get("f", None) is not None and data is None:
            x, y, f = cache["x"], cache["y"], cache["f"]
            r = self.transform.residuals(x, y, f)
            return r if track_grad else r.detach()

        x, y = (cache["x"], cache["y"]) if data is None else (data[0], data[1])
        with torch.set_grad_enabled(track_grad):
            f = self.provider(x)
            r = self.transform.residuals(x, y, f)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad: bool = False):
        x, y = data[0], data[1]
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = self.transform.residuals(x, y, f)
        return r if track_grad else r.detach()

    # ---- JVP/VJP with chain rule ----
    def jvp(self, cache, v: Tensor, out_dim: Optional[int] = None) -> Tensor:
        provider_cache = cache["provider"]
        transform_cache = cache["transform"]

        # provider.jvp is residual-semantics: -(df/dθ·v)
        df_neg = self.provider.jvp(provider_cache, v, out_dim=None)
        df = -df_neg
        return self.transform.jvp(transform_cache, df, out_dim)

    def vjp(self, cache, w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        provider_cache = cache["provider"]
        transform_cache = cache["transform"]

        # u = (∂r/∂f)ᵀ w
        u = self.transform.vjp(transform_cache, w, out_dim)
        provider_vjp = self.provider.vjp(provider_cache, u, out_dim=None)
        return -provider_vjp.flatten()

    # ---- Dense/Diag ----
    def jacobian(self, cache, out_dim: Optional[int] = None) -> Tensor:
        if cache.get("_needs_full_parameter_space", False):
            # Some wrapped providers expose Jacobians in per-output local
            # parameter subspaces. For coupled transforms we must assemble a
            # full-parameter Jacobian using JVP columns.
            P = int(self.num_parameters())
            x = cache["x"]
            B = int(x.shape[0])
            O = int(cache.get("O", getattr(self.transform, "n_outputs", 1)))
            device = x.device
            dt = x.dtype

            eye = torch.eye(P, device=device, dtype=dt)
            if out_dim is None:
                J = torch.empty(B, O, P, device=device, dtype=dt)
                for i in range(P):
                    J[..., i] = self.jvp(cache, eye[i], out_dim=None)
                return J.contiguous()

            J = torch.empty(B, 1, P, device=device, dtype=dt)
            for i in range(P):
                J[:, 0, i] = self.jvp(cache, eye[i], out_dim=out_dim)
            return J.contiguous()

        if not hasattr(self.provider, "jacobian"):
            raise NotImplementedError("Provider does not support explicit Jacobian")

        provider_cache = cache["provider"]
        transform_cache = cache["transform"]

        J_f_neg = self.provider.jacobian(provider_cache, out_dim=None)  # (B,O_in,P) residual semantics
        J_f = -J_f_neg
        df = J_f.transpose(1, 2)  # (B,P,O_in)

        if out_dim is None:
            J_r_T = self.transform.jvp(transform_cache, df, None)  # (B,P,O_out)
            return J_r_T.transpose(1, 2).contiguous()
        j = self.transform.jvp(transform_cache, df, out_dim)  # (B,P)
        return j.unsqueeze(1).contiguous()

    def dense(self, cache, out_dim: Optional[int] = None) -> Tensor:
        J = self.jacobian(cache, out_dim)
        if out_dim is None:
            B, O, P = J.shape
            J_flat = J.view(B * O, P)
        else:
            J_flat = J.squeeze(1)
        return J_flat.T @ J_flat

    def diag(self, cache, out_dim: Optional[int] = None) -> Tensor:
        J = self.jacobian(cache, out_dim)
        if out_dim is None:
            return (J * J).sum(dim=(0, 1))
        return (J.squeeze(1) ** 2).sum(dim=0)

    # ---- Block iteration ----
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        for blk in self.provider.blocks(block_size, shuffle=shuffle):
            output_dim_changed = (
                self._provider_n_outputs is not None
                and int(getattr(self.transform, "n_outputs", self._provider_n_outputs)) != int(self._provider_n_outputs)
            )
            force_full = bool(self._force_full_parameter_space)
            needs_full_parameter_space = output_dim_changed or force_full
            if self.preserve_owner:
                if needs_full_parameter_space and isinstance(blk, dict) and torch.is_tensor(blk.get("dimension_map", None)):
                    b = dict(blk)
                    b["dimension_map"] = torch.full_like(b["dimension_map"], -1)
                    yield b
                else:
                    yield blk
            else:
                b = dict(blk)
                b["owner"] = id(self)
                if needs_full_parameter_space and torch.is_tensor(b.get("dimension_map", None)):
                    b["dimension_map"] = torch.full_like(b["dimension_map"], -1)
                yield b

    def pre_block(self, p_vec: Tensor, **kw):
        self.provider.pre_block(p_vec, **kw)

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)
