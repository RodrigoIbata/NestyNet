# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from nestynet.adaptors._protocols import LAProvider
from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor


class ResNetBlockAdaptor(torch.nn.Module, LAProvider):
    """Identity-skip wrapper: ``x -> inner(x) + x``.

    This wrapper is intentionally thin:
    - Parameter-space operators are identical to the wrapped provider because
      the skip path carries no trainable parameters.
    - Input gradients gain the identity contribution.
    - Input Hessians / projected traces are unchanged.

    The wrapper only supports shape-preserving providers whose output dimension
    matches the input feature dimension.
    """

    canonical_init_dispatch_priority = 100

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

        self._device = getattr(inner, "device", None) or getattr(inner, "_device", None)
        if self._device is None:
            for p in inner.parameters():
                self._device = p.device
                break
            else:
                self._device = torch.device("cpu")

        self.time_conditioned = bool(
            getattr(inner, "time_conditioned", False)
            or getattr(getattr(inner, "base_model", None), "time_conditioned", False)
        )
        self.base_model = getattr(inner, "base_model", inner)

        self._input_dim = self._infer_input_dim(inner)
        self._output_dim = self._infer_output_dim(inner)
        if self._input_dim <= 0 or self._output_dim <= 0:
            raise ValueError(
                "ResNetBlockAdaptor could not infer the wrapped provider's input/output dimensions."
            )
        if self._input_dim != self._output_dim:
            raise ValueError(
                f"ResNetBlockAdaptor requires shape preservation, got input dim "
                f"{self._input_dim} and output dim {self._output_dim}."
            )

    def _infer_input_dim(self, provider: torch.nn.Module) -> int:
        stage0 = getattr(provider, "stage0", None)
        if stage0 is not None:
            bm0 = getattr(stage0, "base_model", None)
            if bm0 is not None and hasattr(bm0, "Nx_size"):
                return int(bm0.Nx_size)

        bm = getattr(provider, "base_model", None)
        if bm is not None and hasattr(bm, "Nx_size"):
            return int(bm.Nx_size)

        if hasattr(provider, "Nx_size"):
            return int(provider.Nx_size)

        return -1

    def _infer_output_dim(self, provider: torch.nn.Module) -> int:
        if hasattr(provider, "O"):
            try:
                return int(provider.O)
            except Exception:
                pass

        bm = getattr(provider, "base_model", None)
        if bm is not None and hasattr(bm, "Nout_size"):
            return int(bm.Nout_size)

        if hasattr(provider, "Nout_size"):
            return int(provider.Nout_size)

        return -1

    def _coerce_skip_to_ref(self, x, ref: torch.Tensor) -> torch.Tensor:
        x_t = torch.as_tensor(x, device=ref.device, dtype=ref.dtype)
        if x_t.shape == ref.shape:
            return x_t
        if x_t.ndim + 1 == ref.ndim and ref.shape[-1] == 1 and x_t.shape == ref.shape[:-1]:
            return x_t.unsqueeze(-1)
        raise ValueError(
            f"ResNetBlockAdaptor skip path shape mismatch: input shape {tuple(x_t.shape)} "
            f"is not compatible with wrapped output shape {tuple(ref.shape)}."
        )

    def _parse_supervised_data(self, data):
        if self.time_conditioned:
            if not isinstance(data, (tuple, list)) or len(data) not in (3, 4):
                raise ValueError("time-conditioned ResNetBlockAdaptor expects (x,t,y) or (x,t,y,y_sigma)")
            x, t, y = data[0], data[1], data[2]
            y_sigma = data[3] if len(data) == 4 else None
            return x, t, y, y_sigma

        if not isinstance(data, (tuple, list)) or len(data) not in (2, 3):
            raise ValueError("ResNetBlockAdaptor expects (x,y) or (x,y,y_sigma)")
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) == 3 else None
        return x, None, y, y_sigma

    def _shift_target(self, x, y, *, device=None, dtype=None) -> torch.Tensor:
        y_t = torch.as_tensor(y, device=device or self._device, dtype=dtype)
        if y_t.ndim == 1:
            y_t = y_t.unsqueeze(1)
        x_t = self._coerce_skip_to_ref(x, y_t)
        return y_t - x_t

    def canonical_default_segments(self) -> list[int]:
        if isinstance(self.inner, DualSegmentedAdaptor):
            bm = self.inner.stage0.base_model
        else:
            bm = getattr(self.inner, "base_model", self.inner)
        if not hasattr(bm, "num_segments"):
            raise AttributeError(f"{type(self.inner).__name__} does not expose num_segments")
        return list(range(int(bm.num_segments)))

    # ------------------------------------------------------------------
    # Parameter facade
    # ------------------------------------------------------------------
    def num_parameters(self) -> int:
        return int(self.inner.num_parameters())

    @property
    def n_params(self) -> int:
        return self.num_parameters()

    @property
    def n_outputs(self) -> int:
        return int(self._output_dim)

    @property
    def device(self):
        return self._device

    # ------------------------------------------------------------------
    # Forward / residuals
    # ------------------------------------------------------------------
    def forward(self, x, t=None, *args, **kwargs):
        if self.time_conditioned:
            if t is None:
                raise TypeError("ResNetBlockAdaptor.forward expects (x, t) when time_conditioned=True")
            f_inner = self.inner(x, t, *args, **kwargs)
        else:
            f_inner = self.inner(x, *args, **kwargs)
        return f_inner + self._coerce_skip_to_ref(x, f_inner)

    def build_cache(self, data, **kw):
        inner_cache = self.inner.build_cache(data, **kw)
        if not isinstance(inner_cache, dict):
            raise TypeError("ResNetBlockAdaptor expects dict-like caches from the wrapped provider")

        cache = dict(inner_cache)
        f_inner = cache.get("f", None)
        if f_inner is None:
            x = cache["x"]
            t = cache.get("t", None)
            f_inner = self.inner(x, t) if self.time_conditioned else self.inner(x)
        cache["inner_cache"] = inner_cache
        cache["f_inner"] = f_inner
        cache["f"] = f_inner + self._coerce_skip_to_ref(cache["x"], f_inner)
        return cache

    def residuals(self, cache, data=None, track_grad: bool = False):
        if data is None:
            x, t, y = cache["x"], cache.get("t", None), cache["y"]
            f = cache.get("f", None)
        else:
            x, t, y, _y_sigma = self._parse_supervised_data(data)
            f = None

        if f is None:
            with torch.set_grad_enabled(track_grad):
                f = self.forward(x, t) if self.time_conditioned else self.forward(x)
        r = y - f
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad: bool = False):
        x, t, y, _y_sigma = self._parse_supervised_data(data)
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x, t) if self.time_conditioned else model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------
    # Analytic parameter-space ops: unchanged from the wrapped provider
    # ------------------------------------------------------------------
    def jvp(self, cache, v, out_dim=None):
        return self.inner.jvp(cache, v, out_dim=out_dim)

    def vjp(self, cache, w, out_dim=None, **kw):
        return self.inner.vjp(cache, w, out_dim=out_dim, **kw)

    def jacobian(self, cache, out_dim=None):
        return self.inner.jacobian(cache, out_dim=out_dim)

    def diag(self, cache, out_dim=None):
        return self.inner.diag(cache, out_dim=out_dim)

    def dense(self, cache, out_dim=None):
        return self.inner.dense(cache, out_dim=out_dim)

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        fn = getattr(self.inner, "residual_hessian_jvp_from_cache", None)
        if callable(fn):
            return fn(cache, v, correction_weights=correction_weights, out_dim=out_dim)
        return None

    # ------------------------------------------------------------------
    # Input derivatives
    # ------------------------------------------------------------------
    def grad(self, cache_or_x, out_dim=None, allow_unused=False):
        g_inner = self.inner.grad(cache_or_x, out_dim=None, allow_unused=allow_unused)
        if g_inner.dim() == 2:
            g_inner = g_inner.unsqueeze(1)

        x = cache_or_x["x"] if isinstance(cache_or_x, dict) else cache_or_x
        x_ref = torch.as_tensor(x, device=g_inner.device, dtype=g_inner.dtype)
        if x_ref.ndim == 1:
            x_ref = x_ref.unsqueeze(-1)
        B, Nx = int(x_ref.shape[0]), int(x_ref.shape[1])
        eye = torch.eye(Nx, device=g_inner.device, dtype=g_inner.dtype).expand(B, Nx, Nx)
        g_total = g_inner + eye
        return g_total[:, int(out_dim)] if out_dim is not None else g_total

    def grad_grad(self, cache_or_x, out_dim=None, allow_unused=False):
        return self.inner.grad_grad(cache_or_x, out_dim=out_dim, allow_unused=allow_unused)

    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self.inner.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def grad_grad_analytic_vjp_from_cache(self, cache, W4_x, out_dim=None):
        return self.inner.grad_grad_analytic_vjp_from_cache(cache, W4_x, out_dim=out_dim)

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        return self.inner.grad_grad_trace_from_cache(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self.inner.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self.inner.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim=out_dim)

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self.inner.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self.inner.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def grad_analytic_jacobian(self, x, segments=None):
        return self.inner.grad_analytic_jacobian(x, segments=segments)

    # ------------------------------------------------------------------
    # Optimizer plumbing
    # ------------------------------------------------------------------
    def pre_block(self, block, *, theta: torch.Tensor | None = None):
        if hasattr(self.inner, "pre_block"):
            return self.inner.pre_block(block, theta=theta)
        return None

    def blocks(self, *args, **kwargs):
        for blk in self.inner.blocks(*args, **kwargs):
            if isinstance(blk, dict):
                b = dict(blk)
                b["owner"] = id(self)
                yield b
            else:
                try:
                    setattr(blk, "owner", id(self))
                except Exception:
                    pass
                yield blk

    def prepare_epoch(self, epoch: int, *, device):
        if hasattr(self.inner, "prepare_epoch"):
            self.inner.prepare_epoch(epoch, device=device)

    def linear_refinement(self, *args, **kwargs):
        fn = getattr(self.inner, "linear_refinement", None)
        if callable(fn):
            return fn(*args, **kwargs)
        return None, None

    def base_models(self):
        if hasattr(self.inner, "base_models"):
            return self.inner.base_models()
        return [self.base_model]

    def requests_primary(self, bm) -> bool:
        if hasattr(self.inner, "requests_primary"):
            return self.inner.requests_primary(bm)
        return bm is self.base_model

    def output_major(self, bm) -> bool:
        if hasattr(self.inner, "output_major"):
            return self.inner.output_major(bm)
        return False

    # ------------------------------------------------------------------
    # Canonical initialisation
    # ------------------------------------------------------------------
    def canonical_initialize(
        self,
        lm_optimizer,
        *,
        x_train,
        y_train,
        y_sigma=None,
        segments: Sequence[int] | None = None,
        config: Mapping[str, Any] | None = None,
        device=None,
        dtype=None,
    ):
        if segments is None:
            segments = self.canonical_default_segments()

        x_t = torch.as_tensor(x_train, device=device or self._device, dtype=dtype)
        y_shift = self._shift_target(x_t, y_train, device=x_t.device, dtype=x_t.dtype)
        sigma_t = None if y_sigma is None else torch.as_tensor(y_sigma, device=x_t.device, dtype=x_t.dtype)

        from nestynet.training_utils.canonical_init import (
            _canonical_init_dual,
            _canonical_init_single,
        )

        if isinstance(self.inner, DualSegmentedAdaptor):
            return _canonical_init_dual(
                self.inner,
                lm_optimizer,
                x_train=x_t,
                y_train=y_shift,
                y_sigma=sigma_t,
                segments=segments,
                config=config,
                device=x_t.device,
                dtype=x_t.dtype,
            )

        return _canonical_init_single(
            self.inner,
            lm_optimizer,
            x_train=x_t,
            y_train=y_shift,
            y_sigma=sigma_t,
            segments=segments,
            config=config,
            device=x_t.device,
            dtype=x_t.dtype,
        )

    def _single_canonical_target(self, attr: str):
        for obj in (self.inner, getattr(self.inner, "base_model", None)):
            if obj is not None and hasattr(obj, attr):
                return obj
        raise AttributeError(
            f"{type(self.inner).__name__} does not support {attr}; "
            "for dual wrapped models use training_utils.canonical_initialize_model()."
        )

    @torch.no_grad()
    def canonical_init_affine_ls(self, x, y, y_sigma=None, **kwargs):
        target = self._single_canonical_target("canonical_init_affine_ls")
        return target.canonical_init_affine_ls(x, self._shift_target(x, y), y_sigma=y_sigma, **kwargs)

    @torch.no_grad()
    def canonical_init_segment_from_residual(self, seg_idx: int, x, r, y_sigma=None, **kwargs):
        target = self._single_canonical_target("canonical_init_segment_from_residual")
        return target.canonical_init_segment_from_residual(seg_idx, x, r, y_sigma=y_sigma, **kwargs)

    @torch.no_grad()
    def canonical_init_greedy(self, x, y, y_sigma=None, **kwargs):
        target = self._single_canonical_target("canonical_init_greedy")
        return target.canonical_init_greedy(x, self._shift_target(x, y), y_sigma=y_sigma, **kwargs)

    # ------------------------------------------------------------------
    # Fallback attribute delegation
    # ------------------------------------------------------------------
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)
