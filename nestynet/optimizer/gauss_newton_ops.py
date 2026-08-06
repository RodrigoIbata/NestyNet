# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# Note to self:
# 	Base models consume sample_weights to weight analytic dense() / diag() correctly.
# 	The mat‑free path (JVP/VJP) still uses row_weight to apply W·(J v) on the fly.
# 	When both are present, we must avoid double-scaling inside ExplicitJTJ / MatFreeJTJ
#   (i.e., we must not also multiply by row_weight_scalar if sample_weights exists).
#   This is to keep segmented operators fully analytic even with per‑sample uncertainties.


import inspect
import itertools
import math
import os
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import psutil
import torch
from torch.utils.data import DataLoader

from nestynet.adaptors._protocols import ExactCurvatureProvider, LAProvider
from nestynet.adaptors._types import ParamBlock, as_block
from nestynet.adaptors.param_refresh import _refresh_NestyNet_params
from nestynet.optimizer import registry
from nestynet.optimizer._protocols import JTJOperator, materialize_dense
from nestynet.optimizer.logging_utils import get_optimizer_logger
from nestynet.utils.dtype_utils import (
    complex_isfinite,
    get_real_dtype,
    hermitian_matmul,
    safe_finfo,
)

_logger = get_optimizer_logger("nestynet.optimizer.gauss_newton")

# --- Robust M-estimators -----------------------------------------------------

def _rho_and_weight(t: torch.Tensor, *, kind: str | None, c: float, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Robust loss ρ(t) and corresponding Gauss-Newton weights.

    Notes
    -----
    We define robust penalties in terms of the *magnitude* |t| so that complex
    residuals are handled correctly. For real residuals this matches the usual
    definitions.

    Returns
    -------
    rho : torch.Tensor
        Robust penalty per element (real-valued).
    w : torch.Tensor
        Robust weight per element, w = ψ(|t|)/|t| with stabilization near 0.
        Real-valued.
    """
    kind = (kind or 'l2').lower()
    at = t.abs()

    if kind in ('l2', 'none', ''):
        rho = 0.5 * at * at
        w = torch.ones_like(at)
        return rho, w

    if kind == 'huber':
        # ρ(a) = 0.5 a^2              , a <= c
        #      = c (a - 0.5 c)        , a >  c
        rho = torch.where(at <= c, 0.5 * at * at, c * (at - 0.5 * c))
        w = torch.where(at <= c, torch.ones_like(at), c / at.clamp_min(eps))
        return rho, w

    if kind == 'cauchy':
        # ρ(a) = 0.5 c^2 log(1 + (a/c)^2)
        u2 = (at / c) ** 2
        rho = 0.5 * (c * c) * torch.log1p(u2)
        w = 1.0 / (1.0 + u2)
        return rho, w

    if kind in ('tukey', 'bisquare', 'biweight'):
        # Tukey biweight (bisquare)
        u = at / c
        u2 = u * u
        mask = at < c
        rho = torch.where(
            mask,
            (c * c / 6.0) * (1 - (1 - u2) ** 3),
            (c * c / 6.0) * torch.ones_like(at),
        )
        w = torch.where(mask, (1 - u2) ** 2, torch.zeros_like(at))
        return rho, w

    raise ValueError(f"Unknown robust loss '{kind}'")


def _fetch_target_sigma(
    cache: dict,
    r: torch.Tensor,
    *,
    opt,
    robust_scale_mode: str | None = None,
    return_is_identity: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, bool]:
    """Return target_sigma broadcastable to r (same shape as r).

    This routine is careful about **complex** residuals:
      - sigma is always treated as **real**, even when r is complex.
      - robust scaling (MAD) is computed on |r|.

    When `return_is_identity=True`, also return a flag that is True when sigma is
    (numerically) all ones.
    """
    device = r.device
    rdtype = get_real_dtype(r.dtype)
    tiny = float(getattr(opt, "vtiny", 1e-16)) if opt is not None else 1e-16

    # If caller put target_sigma explicitly in cache:
    target_sigma = cache.get("target_sigma", None)
    if target_sigma is not None:
        target_sigma = torch.as_tensor(target_sigma, dtype=rdtype, device=device)

        # Reduce any *extra* dims beyond r.ndim via RMS
        if target_sigma.ndim > r.ndim:
            reduce_dims = tuple(range(r.ndim, target_sigma.ndim))
            target_sigma = torch.sqrt((target_sigma * target_sigma).mean(dim=reduce_dims))

        # Broadcast to r
        while target_sigma.ndim < r.ndim:
            target_sigma = target_sigma.unsqueeze(-1)
        try:
            target_sigma = target_sigma.expand(r.shape)
        except RuntimeError as error:
            raise ValueError(
                f"target_sigma shape {tuple(target_sigma.shape)} cannot broadcast "
                f"to residual shape {tuple(r.shape)}"
            ) from error

        if return_is_identity:
            is_identity = torch.allclose(
                target_sigma,
                torch.ones_like(target_sigma),
                rtol=1e-7,
                atol=tiny,
            )
            return target_sigma, bool(is_identity)
        return target_sigma

    # No target_sigma in cache → maybe auto-scale if user requested robust scaling
    if robust_scale_mode is None:
        mode = (getattr(opt, "robust_scale", "none") or "none").lower() if opt is not None else "none"
    else:
        mode = str(robust_scale_mode or "none").lower()
    if mode == "mad":
        # Use |r| for both real and complex residuals
        rr = r.abs().reshape(r.shape[0], -1)
        med = rr.median(dim=0).values
        mad = (rr - med).abs().median(dim=0).values / 0.67448975
        mad = mad.clamp_min(getattr(opt, "tiny", 1e-6) if opt is not None else 1e-6)
        target_sigma = mad.view(*r.shape[1:]).expand(r.shape).to(dtype=rdtype, device=device)
        if return_is_identity:
            return target_sigma, False
        return target_sigma

    # Default: identity scale
    ones = torch.ones(r.shape, dtype=rdtype, device=device)
    if return_is_identity:
        return ones, True
    return ones


def _fetch_importance_weights(
    cache: dict,
    r: torch.Tensor,
    *,
    return_is_identity: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, bool]:
    """Return validated, detached importance weights broadcast to ``r``.

    Providers expose raw residuals and raw derivative products.  This weight is
    combined with uncertainty and robust IRLS weights by the optimizer, giving
    one consistent ``W`` in the objective, ``J.T @ W @ r`` and ``J.T @ W @ J``.
    The mean-loss normalization remains the number of residual rows; this is
    the Monte Carlo convention for weights ``p / q``.
    """
    raw = cache.get("importance_weights", None)
    rdtype = get_real_dtype(r.dtype)
    if raw is None:
        ones = torch.ones(r.shape, dtype=rdtype, device=r.device)
        return (ones, True) if return_is_identity else ones
    if torch.is_tensor(raw) and raw.requires_grad:
        raise ValueError("importance_weights must be parameter-independent and detached")

    weights = torch.as_tensor(raw, dtype=rdtype, device=r.device).detach()
    while weights.ndim > r.ndim and weights.shape[-1] == 1:
        weights = weights.squeeze(-1)
    while weights.ndim < r.ndim:
        weights = weights.unsqueeze(-1)
    try:
        weights = weights.expand(r.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"importance_weights shape {tuple(torch.as_tensor(raw).shape)} "
            f"does not broadcast to residual shape {tuple(r.shape)}"
        ) from exc
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("importance_weights must contain only finite values")
    if bool((weights <= 0).any()):
        raise ValueError("importance_weights must be strictly positive")
    weights = weights.contiguous()
    if return_is_identity:
        return weights, bool(torch.equal(weights, torch.ones_like(weights)))
    return weights


_ROW_METRIC_KEYS = frozenset(
    {"row_weight", "sample_weights", "target_sigma", "y_sigma"}
)


def _without_row_metric(value):
    """Copy a cache spine while removing inherited observation weights."""
    if not isinstance(value, dict):
        return value
    return {
        key: 1.0 if key == "row_weight_scalar" else _without_row_metric(item)
        for key, item in value.items()
        if key not in _ROW_METRIC_KEYS
    }


def _curvature_cache_and_scalar(cache: dict) -> tuple[dict, float | None]:
    """Return the provider cache and the one scalar still owed by the caller."""
    row_weight = cache.get("row_weight")
    if row_weight is not None:
        weighted = dict(cache)
        weighted["sample_weights"] = row_weight
        weighted.pop("row_weight_scalar", None)
        return weighted, None

    scalar = cache.get("row_weight_scalar")
    if scalar is None:
        return cache, None
    return _without_row_metric(cache), float(scalar)


def _row_weight_for_product(
    row_weight: torch.Tensor,
    product: torch.Tensor,
    out_dim: int | None,
) -> torch.Tensor:
    """Select and broadcast a tensor row metric to a residual product."""
    weight = row_weight
    if out_dim is not None and weight.ndim > 1:
        weight = weight[..., out_dim]
    elif (
        out_dim is not None
        and weight.ndim == 1
        and weight.numel() != product.numel()
        and product.numel() > 0
        and weight.numel() % product.numel() == 0
    ):
        output_width = weight.numel() // product.numel()
        weight = weight.reshape(*product.shape, output_width)[..., out_dim]
    if weight.numel() == product.numel():
        return weight.reshape_as(product)
    if weight.ndim == 1 and product.ndim > 1 and weight.shape[0] == product.shape[0]:
        return weight.reshape(weight.shape[0], *([1] * (product.ndim - 1)))
    return weight


def _select_dense_output(H: torch.Tensor, out_dim: int | None) -> torch.Tensor:
    """Normalize provider dense output to one two-dimensional normal block."""
    if H.dim() != 3:
        return H
    if out_dim is None:
        return H.sum(dim=0)
    return H[int(out_dim)] if H.shape[0] > 1 else H[0]


def _select_diag_output(diag: torch.Tensor, out_dim: int | None) -> torch.Tensor:
    """Normalize provider diagonal output to one parameter vector."""
    if diag.dim() != 2:
        return diag
    if out_dim is None:
        return diag.sum(dim=0)
    return diag[int(out_dim)] if diag.shape[0] > 1 else diag[0]


def _functional_data_from_cache(cache: dict):
    """Recover the exact batch used to build an operator's forward cache."""
    data = cache.get("_functional_data")
    if data is not None:
        return data
    x, y = cache["x"], cache["y"]
    y_sigma = cache.get("y_sigma")
    return (x, y, y_sigma) if y_sigma is not None else (x, y)


def _provider_flag(rm, provider, attr: str, default=False) -> bool:
    if provider is not None and hasattr(provider, attr):
        return bool(getattr(provider, attr))
    if rm is not None and hasattr(rm, attr):
        return bool(getattr(rm, attr))
    return bool(default)


def _provider_robust_kind(rm, provider, opt):
    if _provider_flag(rm, provider, "disable_robust_loss", False):
        return None
    return getattr(opt, "robust_loss", None) if opt is not None else None


def _provider_robust_scale_mode(rm, provider, opt) -> str:
    if _provider_flag(rm, provider, "disable_robust_scale", False):
        return "none"
    return (getattr(opt, "robust_scale", "none") or "none") if opt is not None else "none"


def _provider_temperature_scale(rm, provider, temperature: float) -> float:
    if temperature <= 0.0:
        return 1.0
    if _provider_flag(rm, provider, "disable_observation_temperature", False):
        return 1.0
    return 1.0 / (1.0 + float(temperature))


def _provider_num_parameters(pr: LAProvider) -> int:
    if hasattr(pr, "num_parameters") and callable(getattr(pr, "num_parameters")):
        return int(pr.num_parameters())
    return int(getattr(pr, "n_params"))


def _provider_build_cache_for_exact(pr, data, *, segments=None):
    if segments is not None:
        try:
            return pr.build_cache(data, segments=segments)
        except TypeError:
            pass
    if isinstance(data, (tuple, list)) and len(data) == 3 and data[0] is None and data[1] is None and data[2] is None:
        try:
            return pr.build_cache((None, None))
        except Exception:
            pass
        try:
            return pr.build_cache(None)
        except Exception:
            pass
    return pr.build_cache(data)


def _provider_residuals_for_exact(pr, cache, data):
    try:
        return pr.residuals(cache, data, track_grad=True)
    except TypeError:
        try:
            return pr.residuals(cache, data)
        except TypeError:
            return pr.residuals(cache)


def _exact_curvature_module_units(opt, *, max_batches: int | None = None):
    residual_modules = list(getattr(opt, "residual_modules", []) or [])
    if not residual_modules:
        return []

    units = []
    fallback_offsets, cur = {}, 0
    for rm in residual_modules:
        for pr in getattr(rm, "providers", []) or []:
            if id(pr) not in fallback_offsets:
                fallback_offsets[id(pr)] = cur
                cur += _provider_num_parameters(pr)

    with registry.use_provider_offsets(getattr(opt, "provider_offsets", None)):
        for rm in residual_modules:
            for pr in getattr(rm, "providers", []) or []:
                if not isinstance(pr, ExactCurvatureProvider):
                    continue
                use_dl = (getattr(rm, "dataloader", None) is not None) and bool(getattr(pr, "uses_dataloader", True))
                provider_scale = 1.0
                if hasattr(opt, "_distributed_provider_scale"):
                    try:
                        provider_scale = float(opt._distributed_provider_scale(pr, uses_dataloader=use_dl))
                    except Exception:
                        provider_scale = 1.0
                offset = int(registry.provider_offset.get(id(pr), fallback_offsets[id(pr)]))
                if use_dl:
                    batches = rm.prepared_batches(opt.device, max_batches=max_batches)
                else:
                    batches = [(None, None, None)]
                units.append((rm, pr, offset, provider_scale, batches))
    return units


def _assemble_reduced_exact_correction_columns(
    opt,
    Z_solved_local: torch.Tensor,
    *,
    union_amap: torch.Tensor | None,
    S_diag_local: torch.Tensor | None,
    max_batches: int | None = None,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """
    Assemble E'Z for the experimental reduced exact-curvature lane.

    The caller supplies columns Z in the *solved* local geometry. We scatter them to the
    full parameter space, unscale on the right (v = S z), ask providers for
        v -> sum_i c_i ∇² r_i v
    in provider-local coordinates, then rescale back on the left and restrict to the
    current local union to obtain E'Z = S E(SZ).

    This helper may be called from the live LM solve, which otherwise runs under
    ``torch.no_grad()``. Exact-curvature providers use autograd internally, so
    we must locally re-enable grad mode while rebuilding caches/residual graphs.
    """
    if Z_solved_local.ndim != 2 or int(Z_solved_local.shape[1]) == 0:
        return None, {"used": False, "reason": "empty_subspace"}

    n_local, r = int(Z_solved_local.shape[0]), int(Z_solved_local.shape[1])
    total = int(getattr(opt, "total_parameters", n_local))
    if union_amap is None:
        if n_local != total:
            return None, {"used": False, "reason": "missing_union_map"}
        union_idx = torch.arange(total, device=Z_solved_local.device, dtype=torch.long)
    else:
        union_idx = torch.as_tensor(union_amap, device=Z_solved_local.device, dtype=torch.long).flatten()
        if int(union_idx.numel()) != n_local:
            return None, {"used": False, "reason": "union_map_mismatch"}

    Z_global_solved = torch.zeros(total, r, device=Z_solved_local.device, dtype=Z_solved_local.dtype)
    Z_global_solved.index_copy_(0, union_idx, Z_solved_local)

    if S_diag_local is not None:
        S_diag_local = torch.as_tensor(S_diag_local, device=Z_solved_local.device, dtype=Z_solved_local.dtype).flatten()
        if int(S_diag_local.numel()) != n_local:
            return None, {"used": False, "reason": "scale_mismatch"}
        Z_global_unscaled = torch.zeros_like(Z_global_solved)
        Z_global_unscaled.index_copy_(0, union_idx, S_diag_local.view(-1, 1) * Z_solved_local)
    else:
        Z_global_unscaled = Z_global_solved

    max_batches_eff = None if (max_batches is None or int(max_batches) <= 0) else int(max_batches)
    units = _exact_curvature_module_units(opt, max_batches=max_batches_eff)
    if not units:
        return None, {"used": False, "reason": "no_exact_providers"}

    E_global_unscaled = torch.zeros_like(Z_global_unscaled)
    stats = {
        "used": False,
        "provider_hits": 0,
        "provider_candidates": int(len(units)),
        "batch_hits": 0,
        "col_count": int(r),
    }
    robust_c = float(getattr(opt, "robust_c", 1.345))
    eps_small = float(getattr(opt, "vtiny", 1e-16))

    with torch.enable_grad():
        for rm, pr, offset, provider_scale, batches in units:
            P = _provider_num_parameters(pr)
            v_loc = Z_global_unscaled[offset:offset + P]
            if int(v_loc.numel()) == 0:
                continue
            if not bool(torch.any(v_loc != 0).item()):
                continue

            segs = pr._active_segments() if hasattr(pr, "_active_segments") else None
            try:
                pr.pre_block(block=dict(segments=segs))
            except Exception:
                pass

            E_loc_total = torch.zeros_like(v_loc)
            nres_total = 0
            batch_hits = 0
            for data in batches:
                cache = _provider_build_cache_for_exact(pr, data, segments=segs)
                r_rows = _provider_residuals_for_exact(pr, cache, data)
                nres = int(r_rows.numel()) or 1
                nres_total += nres

                robust_kind = _provider_robust_kind(rm, pr, opt)
                robust_scale_mode = _provider_robust_scale_mode(rm, pr, opt)
                target_sigma = _fetch_target_sigma(cache, r_rows, opt=opt, robust_scale_mode=robust_scale_mode)
                importance = _fetch_importance_weights(cache, r_rows)
                t = r_rows / target_sigma
                _, w_rb = _rho_and_weight(t, kind=robust_kind, c=robust_c, eps=eps_small)
                correction_weights = (
                    importance * w_rb / (target_sigma * target_sigma)
                ) * r_rows

                out = pr.residual_hessian_jvp_from_cache(
                    cache,
                    v_loc,
                    correction_weights=correction_weights.detach(),
                    out_dim=None,
                )
                if out is None:
                    continue
                out_t = torch.as_tensor(out, device=E_loc_total.device, dtype=E_loc_total.dtype)
                if out_t.shape != E_loc_total.shape:
                    try:
                        out_t = out_t.reshape_as(E_loc_total)
                    except Exception:
                        continue
                E_loc_total = E_loc_total + out_t
                batch_hits += 1

            if batch_hits == 0 or nres_total <= 0:
                continue
            total_scale = (float(getattr(rm, "weight", 1.0)) * provider_scale) / float(rm._normalization_denominator(nres_total))
            E_global_unscaled[offset:offset + P] = E_global_unscaled[offset:offset + P] + (total_scale * E_loc_total)
            stats["used"] = True
            stats["provider_hits"] += 1
            stats["batch_hits"] += batch_hits

    if not stats["used"]:
        stats["reason"] = "no_provider_contribution"
        return None, stats

    E_local_unscaled = E_global_unscaled.index_select(0, union_idx)
    if S_diag_local is not None:
        E_local_scaled = S_diag_local.view(-1, 1) * E_local_unscaled
    else:
        E_local_scaled = E_local_unscaled
    stats["local_norm"] = float(E_local_scaled.norm().item()) if E_local_scaled.numel() else 0.0
    return E_local_scaled, stats

def _apply_matvec(op, v: torch.Tensor) -> torch.Tensor:
    """Apply a linear operator that exposes matvec() or is a bare callable."""
    mv = getattr(op, "matvec", None)
    if callable(mv):
        return mv(v)
    if callable(op):
        return op(v)
    raise TypeError("linear operator must expose matvec() or be callable")


def matmat_via_matvec(op, V: torch.Tensor) -> torch.Tensor:
    """Fallback block product A @ V via one matvec per column."""
    if V.dim() == 1:
        return _apply_matvec(op, V)
    R = int(V.shape[1])
    if R == 0:
        n = int(getattr(op, "shape", (V.shape[0], V.shape[0]))[0])
        return V.new_zeros(n, 0)
    cols = [_apply_matvec(op, V[:, j]) for j in range(R)]
    return torch.stack(cols, dim=1)


def linop_matmat(op, V: torch.Tensor) -> torch.Tensor:
    """Block product A @ V, preferring a native ``matmat`` when available."""
    mm = getattr(op, "matmat", None)
    if callable(mm):
        return mm(V)
    return matmat_via_matvec(op, V)


class ExplicitJTJ:
    """
    Lazy dense Gauss-Newton block.

    We only build the full [P,P] Hessian once, the first time any of .dense(), .matvec() or .diag() is called.
    """
    def __init__(self, cache, model, residual_fn, out_dim, *, dimension_map=None, global_map=None, size_ok=True):
        self._cache          = cache
        self._model          = model
        self._res_fn         = residual_fn
        self._out_dim        = out_dim
        self._size_ok        = size_ok
        if self._cache['SegmentedModel']:
            self._dimension_map  = dimension_map
            self._global_map     = global_map
        else:
            self._dimension_map = None
            self._global_map    = slice(None)

        # Exact functional-call batch, including uncertainty/time metadata.
        self._data = _functional_data_from_cache(cache)
        self._x, self._y = cache['x'], cache['y']

        # parameter metadata
        items               = list(model.named_parameters())
        self._param_keys    = [k for k,_ in items]
        self._param_shapes  = [t.shape for _,t in items]
        self._param_sizes   = [t.numel() for _,t in items]
        self._cum_sizes     = torch.tensor([0] + self._param_sizes, device=self._x.device).cumsum(0)
        self._P             = self._cum_sizes[-1].item()

        # base leaves and buffers
        self._base_params   = {k: t.detach() for k,t in items}
        self._buffers_dict  = {k: b.detach() for k,b in model.named_buffers()}

        # map to the reduced sub-block
        if self._dimension_map is not None and self._out_dim is not None:
            mask = (self._dimension_map == self._out_dim)
            self._global_map_out_dim = self._global_map[mask]
        else:
            if self._cache['SegmentedModel']:
                self._global_map_out_dim = self._global_map
            else:
                self._global_map_out_dim = slice(None)

        # lazy slots
        self._H    = None
        self._diag = None

    @property
    def has_dense(self) -> bool:
        # “True” only if the constructor said the matrix would fit
        return self._size_ok

    def _build_dense(self):
        """Populate self._H and self._diag exactly once."""
        if self._H is not None:
            return

        _cache, model, k = self._cache, self._model, self._out_dim

        # Optional per-row weights (shape ~ residuals), used to form J^T W J
        w_rows  = self._cache.get("row_weight", None)
        w_alpha = self._cache.get("row_weight_scalar", None)
        use_weighted_autograd = (w_rows is not None)

        H = None
        if hasattr(model, "dense") and callable(model.dense):
            cache_w, provider_scalar = _curvature_cache_and_scalar(self._cache)
            try:
                H = model.dense(cache_w, out_dim=self._out_dim)
            except (AttributeError, NotImplementedError):
                H = None
            if H is not None:
                H = _select_dense_output(H, self._out_dim)
                if provider_scalar is not None:
                    H = provider_scalar * H

        if H is None:
            # Otherwise fall back to small-block autograd (jacrev -> JᵀJ)
            if not self._size_ok:
                raise RuntimeError(
                    "ExplicitJTJ: size of the dense matrix is too large to build it explicitly. "
                    "Use matfree instead."
                )

            # fresh leaves for autograd
            params_leaf = {k: p.clone().requires_grad_(True) for k,p in self._base_params.items()}
            buffers   = self._buffers_dict

            def _fwd(pars, *args, **kwargs):
                return torch.func.functional_call(
                    model,
                    (pars, buffers),
                    args,
                    kwargs,
                )

            def residuals_flat(pars):
                r = self._res_fn(
                    None,
                    lambda *args, **kwargs: _fwd(pars, *args, **kwargs),
                    self._data,
                    track_grad=True,
                )
                if k is not None:
                    r = r[..., k]
                r = r.reshape(-1)
                if use_weighted_autograd:
                    w = w_rows if (k is None or w_rows.dim()==1) else w_rows[..., k]
                    w = w.reshape(-1).clamp_min(safe_finfo(r.dtype).eps)
                    r = torch.sqrt(w) * r
                return r

            r0 = residuals_flat(params_leaf)
            R = int(r0.numel())

            if isinstance(self._global_map_out_dim, slice):
                selected = torch.arange(self._P, device=self._x.device, dtype=torch.long)[self._global_map_out_dim]
            else:
                selected = torch.as_tensor(self._global_map_out_dim, device=self._x.device, dtype=torch.long).flatten()

            def _unflatten_tangent(vec1d: torch.Tensor) -> dict:
                return {
                    key: vec1d[int(self._cum_sizes[i].item()): int(self._cum_sizes[i + 1].item())].view(self._param_shapes[i])
                    for i, key in enumerate(self._param_keys)
                }

            if int(selected.numel()) <= R:
                # For small parameter blocks with many residuals, reverse-mode
                # jacrev scales with R and can be catastrophically slow. Build
                # J by parameter columns with forward-mode JVPs instead.
                flat0 = torch.cat([p.reshape(-1) for p in params_leaf.values()])
                cols = []
                for raw_idx in selected.tolist():
                    tangent_flat = torch.zeros_like(flat0)
                    tangent_flat[int(raw_idx)] = 1
                    tangent = _unflatten_tangent(tangent_flat)
                    _, jv = torch.func.jvp(residuals_flat, (params_leaf,), (tangent,))
                    cols.append(jv.reshape(R))
                if cols:
                    J_analytic = torch.stack(cols, dim=1)
                else:
                    J_analytic = r0.new_zeros((R, 0))
            else:
                # When residual dimension is smaller than parameter dimension,
                # reverse mode is still the cheaper dense-Jacobian fallback.
                J_tree = torch.func.jacrev(residuals_flat)(params_leaf)
                cols = [t.reshape(R, -1) for t in J_tree.values()]
                J_analytic = torch.cat(cols, dim=1)[:, selected]

            # H = JᴴJ in analytic order (Hermitian for complex)
            H = hermitian_matmul(J_analytic)                                   # (Pseg,Pseg)
            if w_alpha is not None:
                H = float(w_alpha) * H

        # ---- finalise ------------------------------------------------------
        self._H    = H.contiguous()
        self._diag = torch.diag(self._H).clone()
        if self._diag.is_complex():
            self._diag = self._diag.real

    @property
    def shape(self):
        P = self._cache['S'] * self._cache['Pseg']
        return (P, P)

    def dense(self) -> torch.Tensor:
        self._build_dense()
        return self._H

    # We don't need matvec() for the explicit operator
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        _logger.warning("ExplicitJTJ warning: matvec() called on explicit JTJ operator. ******** Are you sure you want to do this? ********")
        self._build_dense()
        return self._H @ v

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        self._build_dense()
        return self._H @ V

    def diag(self) -> torch.Tensor:
        if self._diag is None:
            # Prefer analytic diagonal even with per-row weights (via sample_weights)
            if hasattr(self._model, "diag"):
                try:
                    cache_w, provider_scalar = _curvature_cache_and_scalar(self._cache)
                    d = self._model.diag(cache_w, out_dim=self._out_dim)
                    if d is None:
                        raise AttributeError  # unify fallback behavior
                    d = _select_diag_output(d, self._out_dim)
                    if provider_scalar is not None:
                        d = provider_scalar * d

                    self._diag = d.contiguous()
                    if self._diag.is_complex():
                        self._diag = self._diag.real
                    return self._diag
                except (AttributeError, NotImplementedError):
                    # provider has no diag() or declined -> fall back to dense/autograd path
                    pass

            # Fallback: build dense once (this will also handle non-uniform row weights correctly)
            self._build_dense()

        return self._diag

class MatFreeJTJ:
    """
    Matrix-free Gauss-Newton operator:   v -> Jᵀ(J v)

    Parameters
    ----------
    cache        : dict               # from model.build_cache()
    model        : nn.Module | object # must expose analytic vjp/jvp OR we fall back to autograd
    residual_fn  : Callable           # same fun_residuals as passed in the optimiser
    out_dim      : int | None         # None ⇒ all outputs at once
    dtype        : torch.dtype
    """
    def __init__(self, cache, model, residual_fn, out_dim=None, dtype=torch.float64, dimension_map=None, global_map=None):
        self._cache   = cache
        self._model   = model
        self._res_fn  = residual_fn
        self._out_dim = out_dim
        self._dtype   = dtype
        if self._cache['SegmentedModel']:
            self._dimension_map = dimension_map
            self._global_map = global_map
        else:
            self._dimension_map = None
            self._global_map    = slice(None)

        if (self._dimension_map is not None) and (self._global_map is not None) \
           and (self._dimension_map.numel() != self._global_map.numel()):
            raise RuntimeError(
                f"[NestyNet] MatFreeJTJ: dimension_map ({self._dimension_map.numel()}) "
                f"!= global_map ({self._global_map.numel()}). "
                "Use the base model's canonical maps (all_dimension_map/all_global_map)."
            )

        # size of the parameter block ( = S * Pseg from the cache)
        self._P = cache['S'] * cache['Pseg']

        self._diag  = None          # don't do any work yet

        self._data = _functional_data_from_cache(cache)
        self._x, self._y = cache['x'], cache['y']

        self._param_items   = list(model.named_parameters())
        self._param_keys    = [k for k,_ in self._param_items]
        self._param_tensors = [t for _,t in self._param_items]
        self._param_shapes  = [t.shape  for t in self._param_tensors]
        self._param_sizes   = [t.numel() for t in self._param_tensors]
        self._cum_sizes     = torch.tensor([0] + self._param_sizes, device=self._x.device).cumsum(0)
        self._P_total       = self._cum_sizes[-1].item()                     #parameters

        # current parameter values in the same PyTree structure
        self._params_leaf = {k: t.detach() for k, t in model.named_parameters()}
        self._buffers_dict = {k: b.detach() for k, b in model.named_buffers()}

        if self._dimension_map is not None and self._out_dim is not None:
            mask = (self._dimension_map == self._out_dim)
            self._global_map_out_dim = self._global_map[mask]
        else:
            if self._cache['SegmentedModel']:
                self._global_map_out_dim = self._global_map
            else:
                self._global_map_out_dim = slice(None)

    @property
    def has_dense(self) -> bool:
        return False

    # ------------------------------------------------------------------ #
    # helpers                                                            #
    # ------------------------------------------------------------------ #

    def _flatten_params(self, tree):          # dict -> 1-D tensor
        return torch.cat([t.flatten() for t in tree.values()])

    def _unflatten(self, vec1d, param_keys, param_shapes, cum_sizes):
        out = {}
        for i, k in enumerate(param_keys):
            s, e = cum_sizes[i].item(), cum_sizes[i + 1].item()
            out[k] = vec1d[s:e].view(param_shapes[i])
        return out

    def _unflatten_to_dict(self, vec1d: torch.Tensor) -> dict:
        """vec1d -> {name: tensor.view(shape)} with SAME ordering as named_parameters()"""
        out = {}
        for i, key in enumerate(self._param_keys):
            s, e = self._cum_sizes[i].item(), self._cum_sizes[i+1].item()
            out[key] = vec1d[s:e].view(self._param_shapes[i])
        return out

    def _collapse_vjp_rows(self, gradient: torch.Tensor) -> torch.Tensor:
        """Collapse additive provider VJP rows to one parameter vector."""
        if gradient.numel() == self._P:
            return gradient.reshape(-1)
        if gradient.ndim >= 2 and gradient.shape[-1] == self._P:
            return gradient.reshape(-1, self._P).sum(dim=0)
        raise RuntimeError(
            f"{type(self._model).__name__}.vjp returned shape "
            f"{tuple(gradient.shape)} for a {self._P}-parameter normal operator."
        )

    # helper to run the model under a different parameter PyTree
    def _model_with_par(self, par_dict, *args, **kwargs):
        return torch.func.functional_call(
            self._model,
            (par_dict, self._buffers_dict),
            args,
            kwargs,
        )

    def _residuals(self, par_dict):
        """Evaluate residuals while retaining their row structure."""
        r = self._res_fn(
            None,
            lambda *args, **kwargs: self._model_with_par(
                par_dict,
                *args,
                **kwargs,
            ),
            self._data,
            track_grad=True,
        )
        if self._out_dim is not None:
            r = r[..., self._out_dim]
        return r

    # closure returning *flattened* residuals
    def _residuals_flat(self, par_dict):
        return self._residuals(par_dict).reshape(-1)

    def _call(self, params_dict):
        """Functional model call with frozen buffers."""
        buffers = {k: b.detach() for k, b in self._model.named_buffers()}
        return lambda *args, **kwargs: torch.func.functional_call(
            self._model,
            (params_dict, buffers),
            args,
            kwargs,
        )

    # ------------------------------------------------------------------ #
    # public API required by JTJOperator                                 #
    # ------------------------------------------------------------------ #

    @property
    def shape(self):
        return self._P, self._P

    def diag(self) -> torch.Tensor:
        """
        Return diag(JᵀJ) for the current cache, computing it only once.

        Priority
        --------
        1.  analytic_Hessian_diag_from_cache
        2.  analytic_Hessian_from_cache      (take its diagonal)
        3.  autograd fallback  (_calc_diag_batched)
        """
        if self._diag is not None:                 # already cached
            return self._diag

        # Try analytic diagonal first (weighted or not):
        if hasattr(self._model, "diag"):
            try:
                cache_w, provider_scalar = _curvature_cache_and_scalar(self._cache)
                d = self._model.diag(cache_w, out_dim=self._out_dim)
                if d is None:
                    raise AttributeError
                d = _select_diag_output(d, self._out_dim)
                if provider_scalar is not None:
                    d = provider_scalar * d

                self._diag = d.contiguous()
                if self._diag.is_complex():
                    self._diag = self._diag.real
                return self._diag
            except (AttributeError, NotImplementedError):
                pass

        # Next, try analytic dense and take its diagonal:
        if hasattr(self._model, "dense"):
            try:
                cache_w, provider_scalar = _curvature_cache_and_scalar(self._cache)
                H = self._model.dense(cache_w, out_dim=self._out_dim)
                if H is None:
                    raise AttributeError            # provider declined
                H = _select_dense_output(H, self._out_dim)
                if provider_scalar is not None:
                    H = provider_scalar * H

                self._diag = H.diagonal()
                if self._diag.is_complex():
                    self._diag = self._diag.real
                return self._diag

            except (AttributeError, NotImplementedError):
                pass

        # Weighted or generic autograd fallback (jvp loop)
        self._calc_diag_batched(diagonal_batch_size=64)
        return self._diag

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        cache, model, out_dim = self._cache, self._model, self._out_dim
        Jv = None

        w_rows  = cache.get("row_weight", None)
        w_alpha = cache.get("row_weight_scalar", None)

        normal = getattr(model, "normal_matvec", None)
        # normal_matvec is the single-segmented-model (G_Model) fast path.  A composite
        # cache (e.g. DualSegmentedAdaptor, SegmentedModel=False) carries no single-model
        # segment fields, so by default it must use the general jvp/vjp path below.  The
        # exception: a provider that *advertises* a composite-cache-aware normal_matvec
        # (capability flag) supplies a native batched kernel that reads only its child
        # caches — enable its fast path.  Rule: method exists AND advertises this cache.
        if callable(normal) and (bool(cache.get("SegmentedModel", False))
                                 or bool(getattr(model, "normal_matvec_accepts_composite_cache", False))):
            try:
                return normal(
                    cache,
                    v,
                    out_dim=out_dim,
                    row_weight=w_rows,
                    row_weight_scalar=None if w_rows is not None else w_alpha,
                ).flatten()
            except (AttributeError, NotImplementedError):
                pass

        if (hasattr(model, "jvp") and callable(model.jvp) and
            hasattr(model, "vjp") and callable(model.vjp)):
            try:
                Jv = model.jvp(cache, v, out_dim=out_dim)
                if w_rows is not None:
                    Jv = _row_weight_for_product(w_rows, Jv, out_dim) * Jv
                elif w_alpha is not None:
                    Jv = float(w_alpha) * Jv

                return self._collapse_vjp_rows(
                    model.vjp(cache, Jv, out_dim=out_dim)
                )
            except (AttributeError, NotImplementedError):
                pass

        # --- autograd fallback (unweighted already handled above) ---
        return self._matvec_autograd(v)

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        """Block product (JᵀJ) @ V, batching the provider jvp/vjp when it
        exposes multi-direction kernels (one GEMM-shaped pass instead of one
        full jvp+vjp per column)."""
        if V.dim() == 1:
            return self.matvec(V)
        model, cache, out_dim = self._model, self._cache, self._out_dim
        w_rows  = cache.get("row_weight", None)
        w_alpha = cache.get("row_weight_scalar", None)
        normal = getattr(model, "normal_matmat", None)
        # single-segmented-model fast path, or a composite provider that advertises a
        # composite-cache-aware normal_matmat (native batched Jᵀ W J block kernel).
        if callable(normal) and (bool(cache.get("SegmentedModel", False))
                                 or bool(getattr(model, "normal_matmat_accepts_composite_cache", False))):
            try:
                return normal(
                    cache,
                    V,
                    out_dim=out_dim,
                    row_weight=w_rows,
                    row_weight_scalar=None if w_rows is not None else w_alpha,
                )
            except (AttributeError, NotImplementedError):
                pass
        # batched jvp_multi/vjp_multi is a single-segmented-model fast path, or a
        # composite provider that advertises composite-cache-aware batched kernels.
        # A composite that does NOT advertise them falls through to the matvec
        # column-loop, which uses the composite jvp/vjp.
        if ((bool(cache.get("SegmentedModel", False))
             or bool(getattr(model, "jvp_multi_accepts_composite_cache", False))) and
            hasattr(model, "jvp_multi") and callable(getattr(model, "jvp_multi", None)) and
            hasattr(model, "vjp_multi") and callable(getattr(model, "vjp_multi", None))):
            try:
                JV = model.jvp_multi(cache, V.t(), out_dim=out_dim)        # [B, R]
                if w_rows is not None:
                    if w_rows.dim() == 1:
                        w_use = w_rows
                    else:
                        wr = w_rows.reshape(w_rows.shape[0], -1)
                        if out_dim is not None:
                            w_use = wr[:, int(out_dim)]
                        elif wr.shape[1] == 1:
                            w_use = wr[:, 0]
                        else:
                            raise NotImplementedError  # ambiguous weighting -> column loop
                    JV = w_use.reshape(-1, 1) * JV
                elif w_alpha is not None:
                    JV = float(w_alpha) * JV
                return model.vjp_multi(cache, JV, out_dim=out_dim).t()     # [P, R]
            except (AttributeError, NotImplementedError):
                pass
        return matmat_via_matvec(self, V)

    def _matvec_autograd(self, v: torch.Tensor) -> torch.Tensor:
        cache, out_dim = self._cache, self._out_dim
        w_rows  = cache.get("row_weight", None)
        w_alpha = cache.get("row_weight_scalar", None)

        # --- analytic-order  to  canonical-order -----------------
        p_global = torch.zeros(self._P_total, dtype=v.dtype, device=v.device)
        p_global[self._global_map_out_dim] = v

        # tangent PyTree that mirrors named_parameters -------
        tangent_dict = self._unflatten_to_dict(p_global)

        # J v  (forward-mode)
        _, Jv = torch.func.jvp(self._residuals, (self._params_leaf,), (tangent_dict,))

        if w_rows is not None:
            Jv = _row_weight_for_product(w_rows, Jv, out_dim) * Jv
        elif w_alpha is not None:
            Jv = float(w_alpha) * Jv

        # Jᵀ(J v)  (reverse-mode)
        _, vjp_fun = torch.func.vjp(self._residuals_flat, self._params_leaf)
        JTJv_dict = vjp_fun(Jv.reshape(-1))[0]

        # flatten & accumulate
        JTJv = torch.cat([t.flatten() for t in JTJv_dict.values()])[self._global_map_out_dim]
        return JTJv

    def _calc_diag_batched(self, diagonal_batch_size=None):
        """
        Returns diag(JᵀJ)  without building J explicitly.
        """
        P       = self._P             # ************************* NOTE number of parameters here **********

        # Optional per-row weights (ψ(t)/t / σ^2) flattened to match residuals_flat
        w = self._cache.get("row_weight", None)
        w_alpha = self._cache.get("row_weight_scalar", None)

        # ----- fast path: use provider's analytic jvp if available -----
        if hasattr(self._model, "jvp") and callable(self._model.jvp):
            device, dtype = self._x.device, self._x.dtype
            bs = int(diagonal_batch_size or 64)
            outs = []
            for s in range(0, P, bs):
                k = min(P, s+bs)
                # compute bs columns one by one
                vals=[]
                for i in range(s, k):
                    e = torch.zeros(P, device=device, dtype=dtype); e[i] = 1
                    z = self._model.jvp(self._cache, e, out_dim=self._out_dim)
                    z2 = (z.conj() * z).real if z.is_complex() else (z * z)
                    if w is not None:
                        z2 = _row_weight_for_product(w, z2, self._out_dim) * z2
                    vals.append(z2.sum())
                outs.append(torch.stack(vals))
            D_flat = torch.cat(outs, dim=0)
            if w is None and w_alpha is not None and abs(float(w_alpha) - 1.0) > 0.0:
                D_flat = float(w_alpha) * D_flat

            if self._global_map is not None: D_flat = D_flat[self._global_map]
            if self._dimension_map is not None and self._out_dim is not None:
                D_flat = D_flat[(self._dimension_map == self._out_dim)]
            self._diag = D_flat
            if self._diag.is_complex():
                self._diag = self._diag.real
            return self._diag

        # ----- auto-grad fallback: ------------------------------------------
        for p in self._params_leaf.values():
            p.requires_grad_(True)
        params = self._params_leaf

        # ------------------- gather leaves ----------------------------------
        buffers = self._buffers_dict  # already detached in constructor

        def residuals(par_dict):
            def model_fn(*args, **kwargs):
                return torch.func.functional_call(
                    self._model,
                    (par_dict, buffers),
                    args,
                    kwargs,
                )

            rvals = self._res_fn(None, model_fn, self._data, track_grad=True)
            if self._out_dim is not None:
                rvals = rvals[..., self._out_dim]
            return rvals

        def diag_entry(idx):
            vec = torch.nn.functional.one_hot(idx, P).to(self._x.dtype)
            tangent = self._unflatten_to_dict(vec)
            _, z = torch.func.jvp(residuals, (params,), (tangent,))
            z2 = (z.conj() * z).real if z.is_complex() else (z * z)
            if w is not None:
                z2 = _row_weight_for_product(w, z2, self._out_dim) * z2
            return z2.sum()

        # print(f">>> diag_batched   R={residuals_flat(params).numel()}  P={P}", flush=True)
        # Use vmap to compute all diagonal entries at once!
        D_chunks = []
        for s in range(0, P, diagonal_batch_size or P):
            idx = torch.arange(s, min(P, s+(diagonal_batch_size or P)), device=self._x.device)
            D_chunks.append(torch.vmap(diag_entry)(idx))
        D_flat = torch.cat(D_chunks, dim=0)
        if w is None and w_alpha is not None and abs(float(w_alpha) - 1.0) > 0.0:
            D_flat = float(w_alpha) * D_flat

        # reorder into preferred layout (global_map / dimension_map)
        if self._global_map is not None:
            D_flat = D_flat[self._global_map]

        if self._dimension_map is not None and self._out_dim is not None:
            mask = (self._dimension_map == self._out_dim)
            D = D_flat[mask]
        else:
            D = D_flat

        self._diag = D
        if self._diag.is_complex():
            self._diag = self._diag.real
        # so that subsequent calls to .diag() return the cached value.
        return self._diag

class HybridJTJ:
    """
    Wrap **two** implementations that share the same forward cache:

        * .matfree  ->  MatFreeJTJ          (always present)
        * .explicit ->  ExplicitJTJ | None  (None when the dense matrix is impossible to build)

    .matvec() is from the **matrix-free** path.

        * .dense()        -> returns the P*P tensor       (if not too large)
    """
    __slots__ = ("matfree", "explicit", "_diag", "_prefer_dense_diag")

    def __init__(self, matfree: MatFreeJTJ, explicit: ExplicitJTJ | None, *, prefer_dense_diag: bool = False):
        self.matfree  = matfree
        self.explicit = explicit
        self._diag    = None   # lazy
        self._prefer_dense_diag = bool(prefer_dense_diag)

    @property
    def shape(self) -> tuple[int,int]:
        return self.matfree.shape    # (P,P)
    @property
    def has_dense(self) -> bool:
        # Dense is available only if the explicit backend exists *and* fits.
        return (self.explicit is not None) and getattr(self.explicit, "has_dense", False)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        # always use the mat-free apply
        return self.matfree.matvec(v)

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        # always use the mat-free block apply (batched provider kernels)
        return linop_matmat(self.matfree, V)

    def diag(self) -> torch.Tensor:
        # lazy compute-once
        if self._diag is None:
            use_dense = self._prefer_dense_diag and self.explicit is not None and self.has_dense
            if use_dense:
                # In direct/explicit solves, build the dense block first so the
                # explicit backend can reuse its cached diagonal instead of
                # paying for a separate provider diag() path.
                materialize_dense(self.explicit)
                self._diag = self.explicit.diag()
            else:
                self._diag = self.matfree.diag()
        if self._diag.is_complex():
            self._diag = self._diag.real
        return self._diag

    def dense(self) -> torch.Tensor | None:
        if not self.has_dense:
            return None
        return materialize_dense(self.explicit)

class DenseJTJ:
    """Precomputed dense Gauss-Newton operator."""
    __slots__ = ("_H", "_diag")

    def __init__(self, H: torch.Tensor, diag: torch.Tensor | None = None):
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError(f"DenseJTJ expects a square matrix, got shape {tuple(H.shape)}")
        self._H = H.contiguous()
        if diag is not None:
            if diag.ndim != 1 or diag.numel() != H.shape[0]:
                raise ValueError(
                    f"DenseJTJ explicit diag must have shape ({H.shape[0]},), got {tuple(diag.shape)}"
                )
            diag = diag.contiguous()
            self._diag = diag.real if diag.is_complex() else diag
        else:
            self._diag = None

    @property
    def shape(self):
        return self._H.shape

    @property
    def has_dense(self) -> bool:
        return True

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self._H @ v

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        return self._H @ V

    def diag(self) -> torch.Tensor:
        if self._diag is None:
            d = self._H.diagonal()
            self._diag = d.real if d.is_complex() else d
        return self._diag

    def dense(self) -> torch.Tensor:
        return self._H

class SumJTJ:
    """v -> Σ_i op_i·v   with diag / dense support."""
    def __init__(self, ops): self.ops = ops
    @property
    def shape(self): return self.ops[0].shape
    @property
    def has_dense(self) -> bool:
        return all(op.has_dense for op in self.ops)
    def matvec(self, v):
        # All-ShiftedJTJ sums (the common bucket layout) accumulate each
        # child's local product directly into one global buffer, instead of
        # every child allocating and returning its own full-size vector.
        if self.ops and all(isinstance(op, ShiftedJTJ) for op in self.ops):
            out = v.new_zeros(self.shape[0])
            for sh in self.ops:
                if sh.P_local == 0:
                    continue
                sl = slice(sh.offset, sh.offset + sh.P_local)
                out[sl].add_(sh.inner.matvec(v[sl]))
            return out
        # Accumulate in place instead of stacking every child vector
        # (the old `torch.stack([...]).sum(0)` materialized all of them).
        out = None
        for op in self.ops:
            y = op.matvec(v)
            out = y.clone() if out is None else out.add_(y)
        return out
    def matmat(self, V):
        if V.dim() == 1:
            return self.matvec(V)
        if self.ops and all(isinstance(op, ShiftedJTJ) for op in self.ops):
            out = V.new_zeros(self.shape[0], int(V.shape[1]))
            for sh in self.ops:
                if sh.P_local == 0:
                    continue
                sl = slice(sh.offset, sh.offset + sh.P_local)
                out[sl, :].add_(linop_matmat(sh.inner, V[sl, :]))
            return out
        out = None
        for op in self.ops:
            Y = linop_matmat(op, V)
            out = Y.clone() if out is None else out.add_(Y)
        return out
    def diag(self):
        d = torch.stack([op.diag() for op in self.ops]).sum(0)
        return d.real if d.is_complex() else d
    def dense(self):
        if not self.has_dense:
            return None
        return sum(materialize_dense(op) for op in self.ops)

class ShiftedJTJ:
    """Embed a local JTJ operator into the global parameter space."""
    def __init__(self, inner: JTJOperator,
                 offset: int, P_total: int):
        self.inner   = inner
        self.offset  = offset
        self.P_total = P_total
        self.P_local = inner.shape[0]

    # -------------- JTJOperator API ----------------------------------
    @property
    def shape(self):
        return (self.P_total, self.P_total)
    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense

    def matvec(self, v):
        if self.P_local == 0:
            return v.new_zeros(self.P_total)
        vl = v[self.offset:self.offset+self.P_local]
        out_local = self.inner.matvec(vl)
        out = v.new_zeros(self.P_total)
        out[self.offset:self.offset+self.P_local] = out_local
        return out

    def matmat(self, V):
        if V.dim() == 1:
            return self.matvec(V)
        R = int(V.shape[1])
        if self.P_local == 0:
            return V.new_zeros(self.P_total, R)
        Vl = V[self.offset:self.offset+self.P_local, :]
        out_local = linop_matmat(self.inner, Vl)
        out = V.new_zeros(self.P_total, R)
        out[self.offset:self.offset+self.P_local, :] = out_local
        return out

    def diag(self):
        # -------- nothing to contribute --------------------------------
        if self.P_local == 0:
            d0 = self.inner.diag()
            return torch.zeros(self.P_total, dtype=d0.dtype, device=d0.device)

        # -------- local diagonal (normalize shape) ----------------------
        d = self.inner.diag()  # could be (P_local,), (ny,P_local), or flattened (ny*P_local,)

        # normalize to shape (P_local,)
        if d.dim() >= 2:
            d = d.sum(dim=0)  # collapse leading axes -> (P_local,)
        elif d.dim() == 1 and d.numel() != self.P_local:
            if d.numel() % self.P_local != 0:
                raise RuntimeError(f"ShiftedJTJ.diag: unexpected diag length {d.numel()} "
                                f"for P_local={self.P_local}")
            ny = d.numel() // self.P_local
            d = d.view(ny, self.P_local).sum(dim=0)  # -> (P_local,)

        # print(f"ShiftedJTJ.diag() {d.shape=}, {self.P_local=}, {self.P_total=}, {self.offset=}") # TODO remove
        # now embed into the global vector
        out = d.new_zeros(self.P_total)
        out[self.offset : self.offset + self.P_local] = d
        return out

    def dense(self):
        if not self.has_dense:
            return None
        if self.P_local == 0:
            d0 = self.inner.diag()
            return torch.zeros(self.P_total, self.P_total, dtype=d0.dtype, device=d0.device)
        Hloc = materialize_dense(self.inner)
        H = Hloc.new_zeros(self.P_total, self.P_total)
        s = slice(self.offset, self.offset+self.P_local)
        H[s, s] = Hloc
        return H

class WeightedJTJ:
    """A·v  ->  w (A·v)   ;   H  ->  w H   ;   diag -> w diag"""
    def __init__(self, inner: JTJOperator, weight: float):
        self.inner = inner
        self.w = float(weight)

    @property
    def shape(self):   return self.inner.shape
    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense
    def matvec(self, v):   return self.w * self.inner.matvec(v)
    def matmat(self, V):   return self.w * linop_matmat(self.inner, V)
    def diag(self):        return self.w * self.inner.diag()
    def dense(self):
        H = materialize_dense(self.inner)
        return None if H is None else self.w * H


class DampedJTJ:
    """(JᵀJ + λ·diag(D)) as a first-class operator.

    The matfree LM branch used to wrap the damping in a Python closure
    (``lambda v: Aop.matvec(v) + lam*D*v``), which destroyed the operator
    structure: SPLA, deflation and subspace code could then only do
    column-by-column matvecs.  Keeping the damped system as an operator
    preserves ``matmat``/``diag`` for those consumers, and instances are
    callable so they drop into any API that expects a plain matvec closure.

    The instance also counts work: ``n_products`` is total operator columns
    applied (the algorithmic HVP-equivalent count surfaced as
    ``lm_matfree_hvp_count_last``), while ``n_matvec_calls``/``n_matmat_calls``
    record call-level batching — one matmat over 64 columns is 64 products
    but a single batched call.
    """
    def __init__(self, inner, lam, D):
        self.inner = inner
        self.lam = float(lam)
        self.D = D
        self.n_products = 0       # operator columns applied (HVP equivalents)
        self.n_matvec_calls = 0
        self.n_matmat_calls = 0
        self.n_matmat_columns = 0
        self.matvec_ms_total = 0.0
        self.matmat_ms_total = 0.0

    @staticmethod
    def _sync_if_cuda(x: torch.Tensor) -> None:
        try:
            if torch.is_tensor(x) and x.device.type == "cuda":
                torch.cuda.synchronize(x.device)
        except Exception:
            pass

    @property
    def shape(self):
        return self.inner.shape

    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense

    def __call__(self, v):
        return self.matvec(v)

    def matvec(self, v):
        self.n_products += 1
        self.n_matvec_calls += 1
        self._sync_if_cuda(v)
        t0 = time.perf_counter()
        y = self.inner.matvec(v)
        if self.D is None:
            out = y + self.lam * v
        else:
            out = y + self.lam * (self.D * v)
        self._sync_if_cuda(out)
        self.matvec_ms_total += 1e3 * (time.perf_counter() - t0)
        return out

    def matmat(self, V):
        if V.dim() == 1:
            return self.matvec(V)
        self.n_products += int(V.shape[1])
        self.n_matmat_calls += 1
        self.n_matmat_columns += int(V.shape[1])
        self._sync_if_cuda(V)
        t0 = time.perf_counter()
        Y = linop_matmat(self.inner, V)
        if self.D is None:
            out = Y + self.lam * V
        else:
            out = Y + self.lam * (self.D.view(-1, 1) * V)
        self._sync_if_cuda(out)
        self.matmat_ms_total += 1e3 * (time.perf_counter() - t0)
        return out

    def diag(self):
        d = self.inner.diag()
        if self.D is None:
            return d + self.lam
        return d + self.lam * self.D

    def dense(self):
        H = materialize_dense(self.inner)
        if H is None:
            return None
        # in-place diagonal add on a clone — avoids the n×n torch.diag temp
        A = H.clone()
        if self.D is None:
            A.diagonal().add_(self.lam)
        else:
            A.diagonal().add_(self.lam * self.D)
        return A


class DiagAddedJTJ:
    """Add a diagonal term to an existing JTJ operator.

    This is a small utility wrapper used when we want to inject cheap
    curvature approximations (e.g. from a regularizer/penalty) into the
    LM normal equations without densifying the operator.

    The resulting operator represents:

        A = inner + diag(diag_add)

    where ``diag_add`` is a 1-D tensor.
    """

    def __init__(self, inner: JTJOperator, diag_add: torch.Tensor):
        if diag_add.ndim != 1:
            raise ValueError(f"DiagAddedJTJ expects a 1-D diag_add, got {tuple(diag_add.shape)}")
        if int(diag_add.numel()) != int(inner.shape[0]):
            raise ValueError(
                f"DiagAddedJTJ: diag_add length {int(diag_add.numel())} != operator size {int(inner.shape[0])}"
            )
        self.inner = inner
        self.diag_add = diag_add
        self._dense = None

    @property
    def shape(self):
        return self.inner.shape

    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self.inner.matvec(v) + self.diag_add * v

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        if V.dim() == 1:
            return self.matvec(V)
        return linop_matmat(self.inner, V) + self.diag_add[:, None] * V

    def diag(self) -> torch.Tensor:
        return self.inner.diag() + self.diag_add

    def dense(self) -> torch.Tensor | None:
        H = materialize_dense(self.inner)
        if H is None:
            return None
        if self._dense is None:
            self._dense = H + torch.diag_embed(self.diag_add)
        return self._dense

class BlockDiagJTJ:
    """
    Block-diagonal operator made of equally-sized sub-operators.
    The k-th block lives on the slice  [k*P_loc : (k+1)*P_loc].
    """
    def __init__(self, sub_ops: list[JTJOperator]):
        self.sub_ops  = sub_ops
        self.n_blocks = len(sub_ops)
        self.P_loc    = sub_ops[0].shape[0]
        self.P_total  = self.n_blocks * self.P_loc

    # ---------------- JTJOperator interface -----------------
    @property
    def shape(self):            return (self.P_total, self.P_total)
    @property
    def has_dense(self):        return all(op.has_dense for op in self.sub_ops)

    # v  ->  JᵀJ v
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        # (nb , P_loc) view of the incoming vector
        v_blocks = v.view(self.n_blocks, self.P_loc)

        out = torch.zeros_like(v_blocks)
        for k, op in enumerate(self.sub_ops):
            # every sub-operator lives on *its own* P_loc slice, so we can
            # call it directly – no need to build a full-length padded vector
            out[k] = op.matvec(v_blocks[k])

        return out.reshape(-1)

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        if V.dim() == 1:
            return self.matvec(V)
        R = int(V.shape[1])
        v_blocks = V.reshape(self.n_blocks, self.P_loc, R)
        out = torch.zeros_like(v_blocks)
        for k, op in enumerate(self.sub_ops):
            out[k] = linop_matmat(op, v_blocks[k])
        return out.reshape(self.P_total, R)

    # diag(JᵀJ)
    def diag(self) -> torch.Tensor:
        return torch.cat([op.diag() for op in self.sub_ops])

    # optional dense block (only if every sub-block has one)
    def dense(self) -> torch.Tensor | None:
        if not self.has_dense:
            return None
        mats = [materialize_dense(op) for op in self.sub_ops]
        return torch.block_diag(*mats)

class SliceJTJ:
    """
    View onto a JTJ operator that keeps only the columns/rows indexed by *idx*.
    Cost is O(P_full) padding, but PCG now runs in the smaller space P_sub.
    """
    def __init__(self, inner: JTJOperator, idx: torch.Tensor):
        self.inner = inner
        self.idx   = idx.long()           # 1-D (P_sub,)
        self.P_sub = self.idx.numel()

    # --- JTJOperator API --------------------------
    @property
    def shape(self):        return (self.P_sub, self.P_sub)
    @property
    def has_dense(self):    return self.inner.has_dense

    def _pad(self, v_sub: torch.Tensor) -> torch.Tensor:
        if v_sub.dim() == 1:
            full = v_sub.new_zeros(self.inner.shape[0])
            full[self.idx] = v_sub
        else:
            full = v_sub.new_zeros(self.inner.shape[0], v_sub.shape[1])
            full[self.idx, :] = v_sub
        return full

    # v  →  JᵀJ v   (restricted)
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self.inner.matvec(self._pad(v))[self.idx]

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        if V.dim() == 1:
            return self.matvec(V)
        return linop_matmat(self.inner, self._pad(V))[self.idx, :]

    def diag(self) -> torch.Tensor:
        return self.inner.diag()[self.idx]

    def dense(self) -> torch.Tensor | None:
        H = materialize_dense(self.inner)
        return None if H is None else H[self.idx][:, self.idx]

class ScaledJTJ:
    """
    Wrap a Gauss–Newton block H so that the optimiser solves in a *scaled*
    parameter space:

        H' = S · H · S        with   S = diag(s_1 … s_P)

    Here `S` is passed as its diagonal (1-D tensor).  The wrapper is completely
    lazy: it never forms S or the dense H' unless the caller explicitly asks
    for `.dense()`, and even then only if the inner operator can supply a
    dense block.
    """
    __slots__ = ("inner", "S", "_dense")

    # ------------------------------------------------------------------ #
    # construction                                                       #
    # ------------------------------------------------------------------ #
    def __init__(self, inner: JTJOperator, S: torch.Tensor):
        if S.ndim != 1:
            raise ValueError("ScaledJTJ expects a 1-D tensor with the scaling "
                             "diagonal; got shape {}".format(tuple(S.shape)))
        if inner.shape[0] != S.numel():
            raise ValueError("Scaling vector has length {} but inner operator "
                             "acts on {} parameters"
                             .format(S.numel(), inner.shape[0]))
        self.inner = inner
        self.S = S   # keep original dtype / device
        self._dense = None          # filled on first .dense()

    # ------------------------------------------------------------------ #
    # JTJOperator interface                                              #
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int]:
        return self.inner.shape

    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense

    #  H'·v = S·H·(S·v)
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self.S * self.inner.matvec(self.S * v)

    #  H'·V = S·H·(S·V), preserving fused block products through scaling.
    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        if V.dim() == 1:
            return self.matvec(V)
        SV = self.S[:, None] * V
        return self.S[:, None] * linop_matmat(self.inner, SV)

    #  diag(H') = s² ⊙ diag(H)
    def diag(self) -> torch.Tensor:
        return (self.S * self.S) * self.inner.diag()

    #  Dense block only if the underlying operator has one
    def dense(self) -> Optional[torch.Tensor]:
        if not self.inner.has_dense:
            return None
        if self._dense is None:
            H = materialize_dense(self.inner)    # (P,P)
            D = torch.diag(self.S)               # cheap – P×P but only once
            self._dense = D @ H @ D
        return self._dense

    # ------------------------------------------------------------------ #
    # nice to have                                                       #
    # ------------------------------------------------------------------ #
    def __repr__(self):
        return (f"ScaledJTJ(inner={self.inner!r}, "
                f"S=diag(len={self.S.numel()}))")

class SelectJTJ:
    """
    Restrict an existing JTJ operator to the sub-vector p[sel].

    Parameters
    ----------
    op   : any JTJ operator (implements shape, has_dense, mv/matvec, diag)
    sel  : 1-D LongTensor with the *local* column indices to keep
    """
    def __init__(self, op, sel: torch.Tensor):
        self.op   = op
        self.sel  = sel.to(dtype=torch.long)
        self._n   = self.sel.numel()
        self.shape = (self._n, self._n)          # public attribute expected

    # ------------------------------------------------------------------
    # Required by JTJOperator protocol
    # ------------------------------------------------------------------
    @property
    def has_dense(self) -> bool:
        return getattr(self.op, "has_dense", False)

    # matrix–vector product
    def mv(self, v: torch.Tensor) -> torch.Tensor:         # preferred name
        v_full = torch.zeros(self.op.shape[0],
                             dtype=v.dtype, device=v.device)
        v_full[self.sel] = v
        r_full = self.op.mv(v_full) if hasattr(self.op, "mv") else self.op.matvec(v_full)
        return r_full[self.sel]

    # alias for safety (some operators use .matvec)
    matvec = mv

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        if V.dim() == 1:
            return self.matvec(V)
        full = V.new_zeros(self.op.shape[0], V.shape[1])
        full[self.sel, :] = V
        return linop_matmat(self.op, full)[self.sel, :]

    def diag(self) -> torch.Tensor:
        return self.op.diag()[self.sel]

    def dense(self) -> torch.Tensor:
        if not self.has_dense:
            raise RuntimeError("Dense form not available for inner operator")
        D = materialize_dense(self.op)
        return D[self.sel][:, self.sel]

    # keep torch device transfers transparent
    def to(self, *args, **kwargs):
        self.op = self.op.to(*args, **kwargs)
        return self

class SchurJTJ:
    """
    Matrix-free Schur complement wrapper that *preserves local OSTP indexing*

    Given a union operator A over the *block-local* parameter space p = [k; e],
    eliminate the 'e' (typically linear) coordinates while solving for 'k':

        S_λ = (H_kk + λ D_kk) - H_ke · (H_ee + λ D_ee)^{-1} · H_ek

            No reordering, no registry changes.  Uses A.matvec with zero-padding to
    obtain H_kk v_k, H_ek v_k, etc.  Optionally forms dense S_λ once when the
    union has a dense form and we opt-in.
    """
    __slots__ = ("A", "keep", "elim", "P", "Pk", "Pe",
                 "lam", "Dk", "De", "inner_tol", "inner_maxiter",
                 "_dense", "_bound_rhs")

    def __init__(self,
                 A: JTJOperator,
                 keep_idx: torch.Tensor,
                 elim_idx: torch.Tensor,
                 *,
                 D_union: torch.Tensor,
                 lam: float = 0.0,
                 prefer_dense: bool = False,
                 inner_tol: float = 1e-6,
                 inner_maxiter: int = 100):
        self.A    = A
        self.keep = keep_idx.long().contiguous()
        self.elim = elim_idx.long().contiguous()
        self.P    = A.shape[0]
        self.Pk   = int(self.keep.numel())
        self.Pe   = int(self.elim.numel())
        self.lam  = float(lam)

        self.Dk   = D_union[self.keep].contiguous()
        self.De   = D_union[self.elim].contiguous()
        self.inner_tol     = float(inner_tol)
        self.inner_maxiter = int(inner_maxiter)

        self._dense     = None     # optional dense S_λ
        self._bound_rhs = None     # optional: store union RHS for recovery

        # Dense fast-path when available and explicitly requested
        if prefer_dense and self.A.has_dense and self.Pe > 0:
            H = materialize_dense(self.A)            # local OSTP (P,P)
            Aaa = H[self.keep][:, self.keep]
            Abb = H[self.elim][:, self.elim]
            Aab = H[self.keep][:, self.elim]
            Aba = H[self.elim][:, self.keep]
            Cbb = Abb + self.lam * torch.diag_embed(self.De)
            eye = torch.eye(self.Pe, device=H.device, dtype=H.dtype)
            # scale-aware jitter (keeps SPD even when De has zeros)
            scale = float(self.De[self.De > 0].median()) if (self.De > 0).any() else 1.0
            jitter_base = (safe_finfo(H.dtype).eps ** 0.5) * max(scale, 1.0)
            jitter = 0.0
            for _ in range(6):
                try:
                    factored = Cbb if jitter == 0.0 else Cbb + jitter * eye
                    L = torch.linalg.cholesky(factored)
                    X = torch.cholesky_solve(Aba, L)         # solves (Cbb) X = Aba
                    S = Aaa + self.lam * torch.diag_embed(self.Dk) - (Aab @ X)
                    self._dense = 0.5 * (S + S.mH)
                    break
                except Exception:
                    jitter = jitter_base if jitter == 0.0 else 10.0 * jitter
            if self._dense is None:
                # last resort
                X = torch.linalg.pinv(Cbb) @ Aba
                S = Aaa + self.lam * torch.diag_embed(self.Dk) - (Aab @ X)
                self._dense = 0.5 * (S + S.mH)

    # ---- convenience: store union RHS for later recovery (optional) ----
    def bind_rhs(self, g_union: torch.Tensor) -> None:
        self._bound_rhs = g_union.detach().contiguous()

    # -------------- JTJOperator API -----------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return (self.Pk, self.Pk)

    @property
    def has_dense(self) -> bool:
        return self._dense is not None

    def _pad_keep(self, v_k: torch.Tensor) -> torch.Tensor:
        full = v_k.new_zeros(self.P)
        full[self.keep] = v_k
        return full

    def _pad_elim(self, v_e: torch.Tensor) -> torch.Tensor:
        full = v_e.new_zeros(self.P)
        full[self.elim] = v_e
        return full

    def _apply_ee(self, v_e: torch.Tensor) -> torch.Tensor:
        if self.Pe == 0:
            return v_e.new_zeros(v_e.shape)
        Hv = self.A.matvec(self._pad_elim(v_e))[self.elim]
        return Hv + self.lam * (self.De * v_e)

    def _cg_solve_ee(self, rhs_e: torch.Tensor) -> torch.Tensor:
        if self.Pe == 0:
            return rhs_e.new_zeros(rhs_e.shape)
        x   = rhs_e.new_zeros(rhs_e.shape)
        r   = rhs_e.clone()
        eps = safe_finfo(r.dtype).eps

        H_diag = self.A.diag()                 # (P,)
        Hee_diag = H_diag[self.elim].real      # (Pe,)
        De = self.De.real                      # (Pe,)
        M = 1.0 / (Hee_diag + self.lam * De).clamp_min(eps)

        z   = M * r
        p   = z.clone()
        rz  = torch.vdot(r, z).real
        tol = self.inner_tol * max(1.0, float(r.norm()))
        for _ in range(self.inner_maxiter):
            Ap = self._apply_ee(p)
            denom = torch.vdot(p, Ap).real + eps
            alpha = rz / denom
            x = x + alpha * p
            r = r - alpha * Ap
            if r.norm() <= tol:
                break
            z = M * r
            rz_new = torch.vdot(r, z).real
            beta = rz_new / (rz + eps)
            p = z + beta * p
            rz = rz_new
        return x

    def matvec(self, v_keep: torch.Tensor) -> torch.Tensor:
        if self._dense is not None:
            return self._dense @ v_keep
        # q_full = H [v_k ; 0]
        q_full = self.A.matvec(self._pad_keep(v_keep))
        q_k = q_full[self.keep]                          # H_kk v_k
        if self.Pe == 0:
            return q_k + self.lam * (self.Dk * v_keep)
        q_e = q_full[self.elim]                          # H_ek v_k
        y   = self._cg_solve_ee(q_e)                     # (H_ee+λD_ee)^{-1} H_ek v_k
        t_k = self.A.matvec(self._pad_elim(y))[self.keep]  # H_ke y
        return q_k + self.lam*(self.Dk * v_keep) - t_k

    def matmat(self, V_keep: torch.Tensor) -> torch.Tensor:
        if V_keep.dim() == 1:
            return self.matvec(V_keep)
        if self._dense is not None:
            return self._dense @ V_keep
        return matmat_via_matvec(self, V_keep)

    def diag(self) -> torch.Tensor:
        if self._dense is not None:
            return torch.diagonal(self._dense)
        return self.A.diag()[self.keep] + self.lam * self.Dk

    def dense(self) -> Optional[torch.Tensor]:
        return self._dense

    # ---------- RHS reduction and step recovery (local OSTP) ----------
    def reduced_rhs(self, g_union: torch.Tensor) -> torch.Tensor:
        if self.Pe == 0:
            return g_union[self.keep].contiguous()
        gk  = g_union[self.keep].contiguous()
        ge  = g_union[self.elim].contiguous()
        y   = self._cg_solve_ee(ge)
        corr_k = self.A.matvec(self._pad_elim(y))[self.keep]
        return gk - corr_k

    @torch.no_grad()
    def recover_full_step(self,
                          h_keep: torch.Tensor,
                          g_union: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Given h_keep and the union RHS g (if not previously bound), recover the
        *local-union* full step by solving:
            (H_ee + λ D_ee) h_e = g_e - H_ek h_k
        """
        P = int(self.keep.numel() + self.elim.numel())
        out = h_keep.new_zeros(P)
        out[self.keep] = h_keep
        if self.Pe == 0:
            return out
        gu = g_union if g_union is not None else self._bound_rhs
        if gu is None:
            raise RuntimeError("SchurJTJ.recover_full_step: missing union RHS. "
                               "Pass g_union or call .bind_rhs(g_union) earlier.")
        Hek_hk = self.A.matvec(self._pad_keep(h_keep))[self.elim]
        rhs_e  = gu[self.elim] - Hek_hk
        out[self.elim] = self._cg_solve_ee(rhs_e)
        return out

class ResidualsModule:
    """Container that groups *one or more* :class:`LAProvider` instances and an
    optional data loader into a single residual-loss term.

    The optimiser sees a sequence of *ResidualsModule* objects; each module is
    responsible for

    1. **Producing residual vectors** via :pyattr:`fun_residuals`, which the
       optimiser will call repeatedly during line-searches and Jacobian-vector
       products.
    2. **Providing parameter blocks** through :py:meth:`blocks`, so that the
       Levenberg-Marquardt routine can build Gauss-Newton sub-systems block-
       by-block.

    Parameters
    ----------
    providers:
        List of adaptor objects (analytic or autograd) that implement the
        :class:`LAProvider` protocol.  Each provider owns a disjoint subset of
        the global parameter vector and knows how to compute its own residuals
        and Jacobian products.
    dataloader:
        A *PyTorch* :class:`~torch.utils.data.DataLoader` producing ``(x, y)``
        batches **or** *``None``* for analytic/PDE providers that generate their
        own data internally.  Empirical-data modules iterate over the loader
        each LM epoch, analytic modules are called once per epoch with
        ``batch=None``.
    device:
        Target :class:`torch.device` on which residuals should be evaluated.
    weight:
        Scalar objective coefficient *w* applied consistently to the provider
        penalty, gradient, and Gauss-Newton block.  For L2 this is equivalent
        to scaling residual/Jacobian rows by ``sqrt(w)``; raw provider
        residuals remain unchanged.  Default is ``1.0``.
    can_cache:
        If *True* and the *dataloader* yields exactly **one** batch, the module
        will keep a detached copy of that batch on *device* to avoid repeated
        host->device copies.  Default is *False*.
    cache_all_batches:
        If *True*, lazily materialize the entire dataloader as prepared
        device-ready batches and reuse them across LM steps.  This is intended
        for expensive input pipelines when the full dataset should be revisited
        every iteration.  Default is *False*.

    Attributes
    ----------
    fun_residuals:
        A curried function with signature ``(_p, _model, data, track_grad=False)
        -> Tensor`` matching what :class:`Predictive_LM_Optimizer` expects.  It
        simply delegates to :py:meth:`_fun_residuals` so that the optimiser can
        treat analytic and data-driven modules uniformly.

    Notes
    -----
    *ResidualsModule* is deliberately *light-weight*: it does **not** own any
    parameters itself.  All heavy linear-algebra lives inside the wrapped
    providers.  Thus multiple modules can reference the same provider if they
    wish to weigh the same residuals differently.
    """
    def __init__(
        self,
        providers: Sequence[LAProvider],
        dataloader: Optional[DataLoader],
        device: torch.device,
        *,
        weight: float = 1.0,
        normalization: str = "mean",
        can_cache: bool = False,
        cache_all_batches: bool = False,
    ) -> None:

        if not providers:
            raise ValueError("ResidualsModule(...): 'providers' must be a non-empty list of LAProviders.")
        for pr in providers:
            if not isinstance(pr, LAProvider):
                raise TypeError(
                    f"ResidualsModule(...): expected LAProvider adaptor, got {type(pr).__name__}. "
                    "Wrap raw models with SegmentedAdaptor or AutogradAdaptor."
                )

        self.providers  = providers
        self.dataloader = dataloader
        self.device     = device
        self.weight     = float(weight)
        self.normalization = str(normalization or "mean").strip().lower()
        if self.normalization not in {"mean", "sum"}:
            raise ValueError(
                "ResidualsModule(...): normalization must be 'mean' or 'sum', "
                f"got {normalization!r}."
            )
        self.can_cache  = bool(can_cache)
        self.cache_all_batches = bool(cache_all_batches)
        # Auto-enable caching for single-batch dataloaders
        if not self.can_cache and dataloader is not None:
            try:
                if len(dataloader) == 1:
                    self.can_cache = True
            except TypeError:
                pass
        self.x_cache = None
        self.y_cache = None

        # one-batch cache (populated lazily)
        self._cached_x, self._cached_y, self._cached_y_sigma = None, None, None
        self._cached_prepared_batches: list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] | None = None
        self._cached_prepared_batches_device: torch.device | None = None

        # One-shot Jacobian sanity check (FD directional derivative vs provider jvp).
        # Enabled by default, runs once per provider on first real batch.
        self._jac_sanity_enabled = os.environ.get("NESTYNET_JAC_SANITY", "1") not in (
            "0", "false", "False", "no", "NO"
        )
        self._jac_sanity_eps = float(os.environ.get("NESTYNET_JAC_SANITY_EPS", "1e-6"))
        self._jac_sanity_rel_tol = float(os.environ.get("NESTYNET_JAC_SANITY_RTOL", "1e-2"))
        self._jac_sanity_done: set[int] = set()

        # public handle - the optimiser grabs this attribute directly
        self.fun_residuals = self._fun_residuals

    def _normalization_denominator(self, nres_total: int) -> float:
        if self.normalization == "sum":
            return 1.0
        return float(max(1, int(nres_total)))

    @staticmethod
    def make_operator(
        cache: Dict[str, Any],
        model: LAProvider,
        residual_fn: Callable[[Any, Callable[[torch.Tensor], torch.Tensor], Tuple[torch.Tensor, torch.Tensor], bool], torch.Tensor],
        out_dim: Optional[int] | None = None,
        *,
        device: torch.device,
        dimension_map: Optional[torch.Tensor] = None,
        global_map: Union[slice, torch.Tensor, None] = None,
        mem_frac: float = 0.25,
        n_hard_max: int = 15_000,
        prefer_dense_diag: bool = False,
    ) -> List[HybridJTJ]:
        """Build *HybridJTJ* operators (matrix-free + lazy explicit) for one provider.

        The returned list contains one operator per *output dimension* of the
        residual unless *out_dim* is given, in which case a list with exactly one
        element is returned.

        Parameters
        ----------
        cache
            Forward-cache returned by ``model.build_cache``.  Must include the
            fields ``'S'`` (segment multiplier), ``'Pseg'`` (parameters per
            segment) and ``'O'`` (number of output dimensions).
        model
            The provider object that produced *cache*.  Needs to implement at least
            analytic or autograd *jvp*/*vjp* pair for matrix-free multiplication.
        residual_fn
            Callback with *Levenberg-Marquardt* signature ``(p_dummy, model_fn,
            data, track_grad)`` used **only** by the *ExplicitJTJ* fallback when a
            dense Jacobian has to be built via autograd.
        out_dim, default=None
            Select a single output dimension.  ``None`` -> build one operator per
            dimension.
        device
            Compute device - used to decide whether the explicit JᵀJ fits into
            GPU/CPU memory.
            to autograd.
        dimension_map, global_map
            Book-keeping arrays required for segmented providers so that the global
            parameter ordering matches the optimiser's convention.  Forwarded to
            *MatFreeJTJ* / *ExplicitJTJ* constructors untouched.
        mem_frac, n_hard_max
            Heuristics controlling whether a *dense* JᵀJ is attempted.  The dense
            matrix is built only if its size "fits" *and* the provider exposes an
            analytic/explicit Hessian.

        Returns
        -------
        list[HybridJTJ]
            One *HybridJTJ* per processed output dimension.
        """

        P        = cache['S'] * cache['Pseg']
        itemsize = torch.finfo(torch.float64).bits // 8
        bytes_   = P*P*itemsize
        if device.type == "cuda":
            idx = device.index if device.index is not None else torch.cuda.current_device()
            free, _ = torch.cuda.mem_get_info(idx)
        else:
            free = psutil.virtual_memory().available
        size_ok  = (P <= n_hard_max) and (bytes_ < mem_frac*free)

        # Expect lifted, block-length-matched maps:
        if not (isinstance(global_map, torch.Tensor) and isinstance(dimension_map, torch.Tensor)):
            raise RuntimeError("[ResidualsModule.make_operator] global_map and dimension_map must be tensors")
        if global_map.numel() == 0 or dimension_map.numel() == 0:
            raise RuntimeError("[ResidualsModule.make_operator] empty maps")
        if global_map.numel() != dimension_map.numel():
            raise RuntimeError("[ResidualsModule.make_operator] map lengths must match")

        def _dual(k):
            # always create a lazy matrix-free operator
            mf = MatFreeJTJ(cache, model, residual_fn, k, dimension_map=dimension_map, global_map=global_map)

            # create a *lazy* dense operator
            expl = ExplicitJTJ(cache, model, residual_fn, k, dimension_map=dimension_map, global_map=global_map, size_ok=size_ok)

            return HybridJTJ(mf, expl, prefer_dense_diag=prefer_dense_diag)

        if out_dim is not None:
            return [_dual(out_dim)]

        # A wholly non-separable map is one coupled parameter/residual space,
        # not O independent output blocks.
        if bool(torch.all(dimension_map == -1).item()):
            return [_dual(None)]
        return [_dual(k) for k in range(cache['O'])]

    def get_data_batch(
        self,
        batch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Normalise a loader batch to 2-D ``(B, *)`` tensors and move to *device*.

        The returned tensors always have *requires_grad* set so that autograd
        Jacobians inside :class:`AutogradAdaptor` work even for analytic loss
        functions (e.g. cross-entropy).

        Caching is enabled only if *can_cache* is *True* **and** the loader has
        exactly one batch - determined via ``len(dataloader)``.

        If *batch* is *None* we propagate ``(None, None, None)`` to indicate another
        provider (e.g., PDE colocation points).
        """
        if batch is None:
            return None, None, None

        # If we already cached a single-batch run, just reuse it:
        if self.can_cache and self._cached_x is not None:
            return self._cached_x, self._cached_y, self._cached_y_sigma

        # Support (x,y) or (x,y,y_sigma)
        if len(batch) == 2: x, y = batch; y_sigma = None
        elif len(batch) == 3: x, y, y_sigma = batch[0], batch[1], batch[2]
        else: raise ValueError("batch must be (x,y) or (x,y,y_sigma)")
        x = x.to(device)
        y = y.to(device)
        y_sigma = None if y_sigma is None else torch.as_tensor(y_sigma, device=device, dtype=x.dtype)

        x.requires_grad = True
        if y.dtype in (torch.float32, torch.float64, torch.float16,
                       torch.complex64, torch.complex128):
            y.requires_grad = True
        # y_sigma is observational metadata, not part of autograd

        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() > 2:
            x = x.view(-1, x.size(-1))

        if y.dim() == 0:
            y = y.unsqueeze(0).unsqueeze(0)
        elif y.dim() == 1:
            y = y.unsqueeze(-1)
        elif y.dim() > 2:
            # Check if any provider needs 3D targets preserved (e.g., DSSA for multi-step supervision)
            preserve_3d = any(getattr(pr, 'preserve_3d_targets', False) for pr in self.providers)
            if not preserve_3d:
                y = y.view(-1, y.size(-1))
        if y_sigma is not None:
            if y_sigma.dim() == 0: y_sigma = y_sigma.unsqueeze(0).unsqueeze(0)
            elif y_sigma.dim() == 1: y_sigma = y_sigma.unsqueeze(-1)
            elif y_sigma.dim() > 2: y_sigma = y_sigma.view(-1, y_sigma.size(-1))  # keep [B,O]-like

        # Cache only if requested and there's exactly one batch in the loader
        if self.can_cache and self.dataloader is not None:
            try:
                if len(self.dataloader) == 1:
                    self._cached_x, self._cached_y, self._cached_y_sigma = x, y, y_sigma
            except TypeError:
                # len() not supported -> don't cache
                pass

        return x, y, y_sigma

    def clear_data_cache(self) -> None:
        """Drop any prepared-batch cache owned by this residual module."""
        self._cached_x = self._cached_y = self._cached_y_sigma = None
        self._cached_prepared_batches = None
        self._cached_prepared_batches_device = None

    def prepared_batches(
        self,
        device: torch.device,
        *,
        max_batches: int | None = None,
        force_cache: bool = False,
    ) -> list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]]:
        """Return normalized batches, optionally caching the full prepared dataset."""
        want_cache = bool(self.cache_all_batches or force_cache)

        if self.dataloader is None:
            prepared = [(None, None, None)]
            if want_cache:
                self._cached_prepared_batches = prepared
                self._cached_prepared_batches_device = torch.device(device)
            return prepared if max_batches is None else prepared[: int(max_batches)]

        dev = torch.device(device)
        if (
            want_cache
            and self._cached_prepared_batches is not None
            and self._cached_prepared_batches_device == dev
        ):
            prepared = self._cached_prepared_batches
            return prepared if max_batches is None else prepared[: int(max_batches)]

        prepared: list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = []
        dl = self.dataloader if max_batches is None else itertools.islice(self.dataloader, int(max_batches))
        for batch in dl:
            prepared.append(self.get_data_batch(batch, device))

        # A limited request is only a view; caching that prefix would poison a
        # later full-dataset step.
        if want_cache and max_batches is None:
            self._cached_prepared_batches = prepared
            self._cached_prepared_batches_device = dev

        return prepared

    def batch_iter(self, device: torch.device, *, max_batches: int | None = None):
        """Yield ``(x, y, y_sigma)`` tuples, using cached tensors when available.

        When :pyattr:`can_cache` is *True* and the single-batch cache has been
        populated, the cached tensors are returned directly **without** iterating
        the underlying :class:`~torch.utils.data.DataLoader`, avoiding the
        per-batch NumPy→Tensor collation overhead entirely.
        """
        # Fast path: return cached single-batch data without DataLoader iteration.
        # can_cache implies the loader has exactly one batch, so any
        # max_batches >= 1 requests the same single batch.
        if (
            self.can_cache
            and self._cached_x is not None
            and (max_batches is None or int(max_batches) >= 1)
        ):
            yield self._cached_x, self._cached_y, self._cached_y_sigma
            return

        if self.cache_all_batches or self._cached_prepared_batches is not None:
            for data in self.prepared_batches(device, max_batches=max_batches):
                yield data
            return

        if self.dataloader is None:
            yield None, None, None
            return

        dl = self.dataloader if max_batches is None else itertools.islice(self.dataloader, int(max_batches))
        for batch in dl:
            yield self.get_data_batch(batch, device)

    # ------------------------------------------------------------------
    # Interface expected by *Predictive_LM_Optimizer*
    # ------------------------------------------------------------------
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        """
        Yield **ParamBlock** objects (or dict-like blocks normalized to ParamBlock)
        produced by each inner adaptor's `blocks()` method, tagging each with this
        module's `weight`.  The optimiser consumes a single stream from *all*
        residual modules; order is irrelevant.
        """
        for pr in self.providers:  # SegmentedAdaptor / AutogradAdaptor / …
            for blk in pr.blocks(block_size, shuffle):

                owner_id = getattr(blk, "owner", None) or id(pr)
                # ensure the mapping key survives normalization
                if isinstance(blk, dict):
                    blk = dict(blk); blk["owner"] = owner_id
                b: ParamBlock = as_block(blk, device=self.device)
                b.owner = owner_id  # slot exists after patch

                # Module-level weight multiplies provider block's existing weight
                prev_w = float(getattr(b, "weight", 1.0) or 1.0)
                b.weight = float(self.weight) * prev_w

                yield b

    # ------------------------------------------------------------------
    # Private helpers - the *Predictive_LM_Optimizer* calls fun_residuals
    # ------------------------------------------------------------------
    def _fun_residuals(
        self,
        _p_unused: Any,
        _model_unused: Any,
        data: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]],
        *,
        track_grad: bool = False,
    ) -> torch.Tensor:
        """Concatenate the residual vectors of **all** inner providers.

        Parameters
        ----------
        data:
            Tuple ``(x, y)`` coming from :py:meth:`get_data_batch`.
        track_grad:
            If *True* the returned tensor keeps the computation graph; this is
            required when the optimiser wants to form a new Jacobian via
            autograd.  Otherwise the residuals are detached for memory safety.
        """
        if len(data) == 2: x, y = data; y_sigma = None
        else: x, y, y_sigma = data[0], data[1], data[2]
        parts: List[torch.Tensor] = []
        full_data = (x, y, y_sigma)
        for pr in self.providers:
            cache = pr.build_cache(full_data)
            r = pr.residuals(cache, full_data, track_grad=track_grad)
            parts.append(r.reshape(r.shape[0], -1))   # flatten last dims
        return torch.cat(parts, dim=1)                # (batch, ΣR_i)

    @staticmethod
    def _flat_trainable_params(pr: LAProvider) -> Tuple[List[torch.nn.Parameter], torch.Tensor]:
        params = [pp for pp in pr.parameters() if pp.requires_grad]
        if not params:
            return params, torch.empty(0)
        theta = torch.nn.utils.parameters_to_vector(params).detach().clone()
        return params, theta

    @staticmethod
    def _provider_to_tsop_delta(
        pr: LAProvider, v_provider: torch.Tensor, tsop_len: int
    ) -> List[Tuple[str, torch.Tensor]]:
        """
        Candidate mappings from provider-vector coordinates to TSOP parameter order.
        We try both because some providers expose OSTP Jacobian coordinates while
        parameters() stay in TSOP.
        """
        out: List[Tuple[str, torch.Tensor]] = []
        if v_provider.numel() == tsop_len:
            out.append(("identity", v_provider))

        provider_to_tsop = getattr(pr, "_provider_ostp_to_tsop", None)
        if callable(provider_to_tsop) and v_provider.numel() == tsop_len:
            try:
                dv_tsop = provider_to_tsop(v_provider)
                if torch.is_tensor(dv_tsop) and dv_tsop.numel() == tsop_len:
                    out.append(("provider_ostp_to_tsop", dv_tsop.reshape(-1)))
            except Exception:
                pass

        bm = getattr(pr, "base_model", None)
        gm = getattr(bm, "all_global_map", None)
        if torch.is_tensor(gm) and gm.numel() == tsop_len and v_provider.numel() == tsop_len:
            inv = torch.argsort(gm.to(device=v_provider.device, dtype=torch.long), stable=True)
            out.append(("ostp_to_tsop", v_provider.index_select(0, inv)))
        return out

    def _maybe_validate_provider_jvp_fd(
        self,
        pr: LAProvider,
        data: Tuple[Any, ...],
        cache: Dict[str, Any],
        *,
        segments=None,
    ) -> None:
        if not self._jac_sanity_enabled:
            return
        pid = id(pr)
        if pid in self._jac_sanity_done:
            return

        if getattr(pr, 'skip_jac_sanity', False):
            self._jac_sanity_done.add(pid)
            return

        _, theta_seed = self._flat_trainable_params(pr)
        if theta_seed.numel() == 0:
            self._jac_sanity_done.add(pid)
            return

        P = int(pr.num_parameters())
        if P <= 0:
            self._jac_sanity_done.add(pid)
            return

        if theta_seed.numel() < P:
            import warnings
            warnings.warn(
                f"[JAC_SANITY] Skipping FD/JVP check for {type(pr).__name__}: "
                f"parameter vector shorter than num_parameters "
                f"(tsop={theta_seed.numel()}, provider={P}). "
                "This happens with RAS segment subsets.",
                stacklevel=2,
            )
            self._jac_sanity_done.add(pid)
            return

        dev = theta_seed.device
        dt = theta_seed.dtype
        eps = float(self._jac_sanity_eps)
        if not math.isfinite(eps) or eps <= 0:
            eps = 1e-6
        # Central differences have O(h^2) truncation and O(eps_machine/h)
        # roundoff, so the useful single-precision scale is O(eps^(1/3)), not
        # O(eps).  The old 256*eps floor was still too small for complex64
        # composite models and produced false FD/JVP failures after canonical
        # initialization.  Preserve user overrides above the stable floor.
        if get_real_dtype(dt) == torch.float32:
            fd_floor = torch.finfo(torch.float32).eps ** (1.0 / 3.0)
            eps = max(eps, fd_floor)

        # One random direction in provider coordinates.
        g = torch.Generator(device=dev)
        g.manual_seed(12345)
        if torch.is_complex(theta_seed):
            rdt = get_real_dtype(dt)
            vr = torch.randn(P, generator=g, device=dev, dtype=rdt)
            vi = torch.randn(P, generator=g, device=dev, dtype=rdt)
            v = torch.complex(vr, vi).to(dt)
        else:
            v = torch.randn(P, generator=g, device=dev, dtype=dt)
        nv = float(v.norm().item())
        if nv == 0.0:
            v[0] = 1.0 + 0.0j if torch.is_complex(v) else 1.0
            nv = 1.0
        v = v / nv

        # Coordinate-map discovery may lazily replace fitting Parameters.
        # Stabilize that surface before capturing the tensors used by finite
        # differences, then rebuild the probe cache against the live handles.
        map_candidates = self._provider_to_tsop_delta(pr, v, int(theta_seed.numel()))
        if not map_candidates:
            self._jac_sanity_done.add(pid)
            return

        probe_cache = pr.build_cache(data, segments=segments)
        params, theta0 = self._flat_trainable_params(pr)
        if theta0.numel() != theta_seed.numel():
            raise RuntimeError(
                f"[JAC_SANITY] Provider {type(pr).__name__} changed its parameter "
                f"count while materializing coordinate maps "
                f"({theta_seed.numel()} -> {theta0.numel()})."
            )

        # Analytic directional derivative from provider JVP.
        try:
            jv = pr.jvp(probe_cache, v).reshape(-1).detach()
        except Exception as e:
            raise RuntimeError(
                f"[JAC_SANITY] Provider {type(pr).__name__}: failed to evaluate analytic jvp."
            ) from e

        best_name = None
        best_rel = float("inf")
        best_abs = float("inf")
        map_stats: List[str] = []

        def _copy_parameters_(flat: torch.Tensor) -> None:
            """Copy values in-place so version-aware provider caches invalidate."""
            cursor = 0
            for parameter in params:
                count = parameter.numel()
                parameter.copy_(flat[cursor : cursor + count].view_as(parameter))
                cursor += count

        with torch.no_grad():
            for name, dv_tsop in map_candidates:
                try:
                    _copy_parameters_(theta0 + eps * dv_tsop)
                    c_p = pr.build_cache(data, segments=segments)
                    r_p = pr.residuals(c_p, data, track_grad=False).reshape(-1).detach()

                    _copy_parameters_(theta0 - eps * dv_tsop)
                    c_m = pr.build_cache(data, segments=segments)
                    r_m = pr.residuals(c_m, data, track_grad=False).reshape(-1).detach()
                finally:
                    _copy_parameters_(theta0)

                fd = (r_p - r_m) / (2.0 * eps)
                diff = (fd - jv)
                abs_err = float(diff.norm().item())
                denom = max(float(fd.norm().item()), float(jv.norm().item()), 1e-12)
                rel_err = abs_err / denom
                map_stats.append(f"{name}: rel={rel_err:.3e}, abs={abs_err:.3e}")

                if rel_err < best_rel:
                    best_rel = rel_err
                    best_abs = abs_err
                    best_name = name

        self._jac_sanity_done.add(pid)
        if best_rel > float(self._jac_sanity_rel_tol):
            msg = (
                f"[JAC_SANITY] Provider {type(pr).__name__} failed FD/JVP consistency "
                f"(best_map={best_name}, rel={best_rel:.3e}, abs={best_abs:.3e}, "
                f"tol={self._jac_sanity_rel_tol:.3e}). "
                f"Tried mappings: {', '.join(map_stats)}"
            )
            raise RuntimeError(msg)

    @staticmethod
    def _normalize_shared_param_mask(
        param_mask: torch.Tensor | None,
        g_loc: torch.Tensor,
    ) -> torch.Tensor | None:
        if not (isinstance(param_mask, torch.Tensor) and param_mask.dtype == torch.bool):
            return param_mask
        if param_mask.numel() == g_loc.shape[-1]:
            return param_mask.contiguous()
        if g_loc.dim() == 2 and param_mask.numel() == g_loc.numel():
            pm2d = param_mask.view(g_loc.shape)
            if not torch.all(pm2d == pm2d[:1]).item():
                raise RuntimeError(
                    "param_mask differs across outputs; the current LM block "
                    "implementation assumes a single shared parameter subspace "
                    "for all outputs. Split blocks per output or provide a "
                    "per-output masking adaptor."
                )
            return pm2d[0].contiguous()
        return param_mask

    @staticmethod
    def _local_cached_parallel_worker_count(opt, n_batches: int) -> int:
        req = int(getattr(opt, "local_cached_parallel_direct_workers", 0) or 0)
        if req > 0:
            return max(1, min(req, n_batches))
        ncpu = os.cpu_count() or 1
        return max(1, min(n_batches, ncpu))

    @staticmethod
    def _note_local_cached_parallel(
        opt,
        *,
        mode: str,
        reason: str = "",
        batches: int = 0,
        workers: int = 0,
        used: bool = False,
        fallback: bool = False,
    ) -> None:
        if opt is None:
            return
        st = getattr(opt, "state", None)
        if not isinstance(st, dict):
            return
        st["local_cached_parallel_direct_last_mode"] = str(mode)
        st["local_cached_parallel_direct_last_reason"] = str(reason)
        st["local_cached_parallel_direct_last_batches"] = int(max(0, batches))
        st["local_cached_parallel_direct_last_workers"] = int(max(0, workers))
        if used:
            st["local_cached_parallel_direct_used_total"] = 1 + int(st.get("local_cached_parallel_direct_used_total", 0))
        if fallback:
            st["local_cached_parallel_direct_fallback_total"] = 1 + int(st.get("local_cached_parallel_direct_fallback_total", 0))

    @staticmethod
    def _scale_shifted_ops(
        ops_total: list[list["JTJOperator"]] | None,
        scale: float,
    ) -> list[list["JTJOperator"]] | None:
        if ops_total is None:
            return None
        if abs(float(scale) - 1.0) <= 0.0:
            return ops_total

        scaled_ops: list[list["JTJOperator"]] = []
        for ops_k in ops_total:
            scaled_k: list["JTJOperator"] = []
            for op in ops_k:
                if isinstance(op, ShiftedJTJ):
                    scaled_k.append(
                        ShiftedJTJ(
                            WeightedJTJ(op.inner, scale),
                            offset=op.offset,
                            P_total=op.P_total,
                        )
                    )
                else:
                    scaled_k.append(WeightedJTJ(op, scale))
            scaled_ops.append(scaled_k)
        return scaled_ops

    def _accumulate_local_cached_parallel_direct(
        self,
        target_pr: LAProvider,
        batch_data: Sequence[Tuple[Any, ...]],
        *,
        device: torch.device,
        segments,
        dimension_map: torch.Tensor | None,
        weight: float,
        param_mask: torch.Tensor | None,
        baseline_f_total_batches,
        opt,
    ):
        if opt is None:
            return None
        if not bool(getattr(opt, "local_cached_parallel_direct_enable", False)):
            self._note_local_cached_parallel(opt, mode="disabled", reason="feature_off")
            return None
        if getattr(opt, "LM_strategy", None) != "direct_solve":
            self._note_local_cached_parallel(opt, mode="disabled", reason="non_direct_solve")
            return None
        if baseline_f_total_batches is not None:
            self._note_local_cached_parallel(opt, mode="fallback", reason="baseline_shift_unsupported", fallback=True)
            return None
        try:
            if bool(opt._distributed_reduce_enabled()):
                self._note_local_cached_parallel(opt, mode="fallback", reason="distributed_mode", fallback=True)
                return None
        except Exception:
            pass

        prepared = list(batch_data)
        if not prepared:
            self._note_local_cached_parallel(opt, mode="fallback", reason="empty_batches", fallback=True)
            return None

        min_batches = int(getattr(opt, "local_cached_parallel_direct_min_batches", 2) or 2)
        if len(prepared) < max(1, min_batches):
            self._note_local_cached_parallel(
                opt,
                mode="fallback",
                reason=f"too_few_batches:{len(prepared)}",
                batches=len(prepared),
                fallback=True,
            )
            return None

        first_data = prepared[0]
        first_cache = target_pr.build_cache(first_data, segments=segments)
        if not bool(first_cache.get("SegmentedModel", False)):
            self._note_local_cached_parallel(opt, mode="fallback", reason="non_segmented_cache", fallback=True)
            return None
        if not hasattr(target_pr, "dense") or not callable(getattr(target_pr, "dense")):
            self._note_local_cached_parallel(opt, mode="fallback", reason="provider_has_no_dense", fallback=True)
            return None
        if not hasattr(target_pr, "vjp") or not callable(getattr(target_pr, "vjp")):
            self._note_local_cached_parallel(opt, mode="fallback", reason="provider_has_no_vjp", fallback=True)
            return None

        cache0 = first_cache.copy()
        cache0.update({
            "inner": first_cache,
            "adaptor": target_pr,
            "f": first_cache.get("f"),
            "_functional_data": first_data,
        })
        self._maybe_validate_provider_jvp_fd(target_pr, first_data, cache0, segments=segments)

        def _contrib_for_batch(data):
            cache_in = target_pr.build_cache(data, segments=segments)
            cache = cache_in.copy()
            cache.update({
                "inner": cache_in,
                "adaptor": target_pr,
                "f": cache_in.get("f"),
                "_functional_data": data,
            })

            r = target_pr.residuals(cache, data, track_grad=True)
            nres = int(r.numel()) or 1

            robust_kind = _provider_robust_kind(self, target_pr, opt)
            robust_scale_mode = _provider_robust_scale_mode(self, target_pr, opt)
            target_sigma, target_sigma_is_one = _fetch_target_sigma(
                cache_in,
                r,
                opt=opt,
                robust_scale_mode=robust_scale_mode,
                return_is_identity=True,
            )
            importance, importance_is_one = _fetch_importance_weights(
                cache_in,
                r,
                return_is_identity=True,
            )
            t = r / target_sigma
            _, w_rb = _rho_and_weight(
                t,
                kind=robust_kind,
                c=float(getattr(opt, "robust_c", 1.345)),
                eps=float(getattr(opt, "vtiny", 1e-16)),
            )
            W_row = (importance * w_rb / target_sigma.square()).detach()

            row_weight_scalar = None
            use_tensor_weight = False
            if W_row.numel() == 1:
                row_weight_scalar = float(W_row.item())
            else:
                w_min = float(W_row.min().item())
                w_max = float(W_row.max().item())
                tol = float(getattr(opt, "row_weight_uniform_tol", 1e-10))
                if abs(w_max - w_min) <= tol * max(1.0, abs(w_max)):
                    row_weight_scalar = 0.5 * (w_min + w_max)
                else:
                    use_tensor_weight = True

            is_l2 = (robust_kind is None) or (str(robust_kind).lower() in ("", "none", "l2"))
            if not (is_l2 and target_sigma_is_one and importance_is_one):
                if use_tensor_weight:
                    cache["row_weight"] = W_row
                    cache["sample_weights"] = W_row.detach().contiguous()
                else:
                    if abs(float(row_weight_scalar) - 1.0) > 1e-12:
                        cache["row_weight_scalar"] = float(row_weight_scalar)

            b = W_row * r
            cache_h, provider_scalar = _curvature_cache_and_scalar(cache)

            normal_eq = getattr(target_pr, "normal_equations", None)
            if callable(normal_eq):
                try:
                    g_loc, H, D = normal_eq(cache_h, b, out_dim=None)
                    g_loc = g_loc.squeeze(0) if g_loc.dim() > 1 and g_loc.shape[0] == 1 else g_loc
                    if H is None:
                        raise RuntimeError("provider returned None from normal_equations()")
                    if H.dim() == 2:
                        H = H.unsqueeze(0)
                    if D is not None and D.dim() == 1:
                        D = D.unsqueeze(0)
                except (AttributeError, NotImplementedError):
                    g_loc = target_pr.vjp(cache, b).squeeze(0)
                    H = None
                    D = None
            else:
                g_loc = target_pr.vjp(cache, b).squeeze(0)
                H = None
                D = None

            shared_param_mask = self._normalize_shared_param_mask(param_mask, g_loc)
            if (
                isinstance(shared_param_mask, torch.Tensor)
                and shared_param_mask.dtype == torch.bool
                and shared_param_mask.numel() == g_loc.shape[-1]
            ):
                g_loc = g_loc[..., shared_param_mask]
                sel = torch.nonzero(shared_param_mask, as_tuple=True)[0]
            else:
                sel = None

            if H is None:
                H = target_pr.dense(cache_h, out_dim=None)
                if H is None:
                    raise RuntimeError("provider returned None from dense()")
                if H.dim() == 2:
                    H = H.unsqueeze(0)
            if sel is not None:
                H = H.index_select(-2, sel).index_select(-1, sel)

            if D is None and hasattr(target_pr, "diag") and callable(getattr(target_pr, "diag")):
                try:
                    D = target_pr.diag(cache_h, out_dim=None)
                    if D is not None:
                        if D.dim() == 1:
                            D = D.unsqueeze(0)
                except Exception:
                    D = None
            if D is None:
                D = torch.diagonal(H, dim1=-2, dim2=-1).contiguous()
            if D is not None:
                if D.dim() == 1:
                    D = D.unsqueeze(0)
                if sel is not None:
                    D = D.index_select(-1, sel)

            if provider_scalar is not None and abs(provider_scalar - 1.0) > 1e-12:
                H = provider_scalar * H
                D = provider_scalar * D

            return g_loc, H, D, shared_param_mask, nres

        workers = self._local_cached_parallel_worker_count(opt, len(prepared))
        try:
            if workers <= 1:
                results = [_contrib_for_batch(data) for data in prepared]
            else:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    results = list(ex.map(_contrib_for_batch, prepared))
        except Exception as exc:
            self._note_local_cached_parallel(
                opt,
                mode="fallback",
                reason=f"exception:{type(exc).__name__}",
                batches=len(prepared),
                workers=workers,
                fallback=True,
            )
            return None

        g_total = None
        H_total = None
        D_total = None
        shared_param_mask = None
        nres_total = 0
        diag_all_available = True
        for g_loc, H_loc, D_loc, shared_pm, nres_loc in results:
            if shared_param_mask is None and isinstance(shared_pm, torch.Tensor):
                shared_param_mask = shared_pm
            g_total = g_loc if g_total is None else (g_total + g_loc)
            H_total = H_loc if H_total is None else (H_total + H_loc)
            if D_loc is None:
                diag_all_available = False
                D_total = None
            elif diag_all_available:
                D_total = D_loc if D_total is None else (D_total + D_loc)
            nres_total += int(nres_loc)

        if g_total is None or H_total is None or nres_total <= 0:
            self._note_local_cached_parallel(opt, mode="fallback", reason="no_contributions", fallback=True)
            return None

        scale_total = float(weight) / self._normalization_denominator(nres_total)
        g_total = scale_total * g_total
        H_total = scale_total * H_total
        if D_total is not None:
            D_total = scale_total * D_total

        dm_full = dimension_map
        if dm_full is None:
            separable = False
        else:
            dm_block = dm_full
            if isinstance(shared_param_mask, torch.Tensor) and shared_param_mask.dtype == torch.bool:
                Pm = int(shared_param_mask.numel())
                if dm_full.numel() == Pm:
                    dm_block = dm_full[shared_param_mask]
                elif dm_full.numel() % Pm == 0:
                    nstack = dm_full.numel() // Pm
                    dm_block = dm_full.reshape(nstack, Pm)[:, shared_param_mask].reshape(-1)
            separable = bool(torch.all(dm_block != -1))

        ny = int(H_total.shape[0]) if H_total.dim() == 3 else 1
        ops_total = [[] for _ in range(ny)]
        if H_total.dim() == 2:
            H_total = H_total.unsqueeze(0)
        for k in range(ny):
            Hk = H_total[k]
            Dk = None
            if D_total is not None:
                Dk = D_total[k] if D_total.dim() == 2 else D_total
            ops_total[k].append(ShiftedJTJ(DenseJTJ(Hk, diag=Dk), offset=0, P_total=Hk.shape[0]))

        self._note_local_cached_parallel(
            opt,
            mode="active",
            reason="ok",
            batches=len(prepared),
            workers=workers,
            used=True,
        )
        return g_total, ops_total, separable, shared_param_mask

    def accumulate(self, p, device, *, weight: float = 1.0, max_batches: int | None = None, **kw):
        """
        Return the contribution of **the one inner provider that owns the current block**.

        Parameters forwarded from _blockwise_lm_update:
            segments, global_map, analytic_map, dimension_map ...

        Output (g, ops, separable, analytic_map) has the same contract as ResidualsModule.accumulate.
        When ``need_ops=False``, skip JTJ/operator construction and return only
        gradient-side data. This is used by L-BFGS / gradient-only paths.
        """
        segments       = kw.get("segments")
        dimension_map  = kw.get("dimension_map")   # provider-local dimension ids
        global_map     = kw.get("global_map")      # provider-local per-model GLOBAL
        analytic_map   = kw.get("analytic_map")    # provider-local OSTP->TSOP gather
        need_ops       = bool(kw.get("need_ops", True))

        # ------------------------------------------------------------------
        # 1)  Identify which inner provider owns this analytic_map
        # ------------------------------------------------------------------
        target_pr = None
        owner = kw.get("owner", None)
        if owner is not None:
            for root in self.providers:
                for pr in registry.iter_provider_graph(root):
                    if id(pr) == owner:
                        target_pr = root
                        break
                if target_pr is not None:
                    break
        if target_pr is None:
            # Ambiguity is a logic bug; fail loudly in dev builds.
            raise RuntimeError(
                "ResidualsModule.accumulate: block without owner; "
                "ensure ParamBlock.owner is set and propagated."
            )
            # for pr in self.providers:
            #     off = registry.provider_offset.get(id(pr), 0)
            #     P_pr = int(pr.num_parameters())
            #     if torch.is_tensor(analytic_map) and analytic_map.numel() and int(analytic_map.max()) < P_pr:
            #         target_pr = pr
            #         break
        # ---- LOCAL → UNIVERSAL lift (single source of truth) -----------------
        if not (torch.is_tensor(analytic_map) and torch.is_tensor(global_map)):
            raise RuntimeError("[ResidualsModule.accumulate] provider must supply tensor maps")
        off = registry.provider_offset.get(id(target_pr), 0)
        P_pr = int(target_pr.num_parameters())
        if int(analytic_map.min()) < 0 or int(analytic_map.max()) >= P_pr:
            raise RuntimeError("[ResidualsModule.accumulate] analytic_map must be LOCAL in [0, P_provider)")
        if int(global_map.min()) < 0 or int(global_map.max()) >= P_pr:
            raise RuntimeError("[ResidualsModule.accumulate] global_map must be LOCAL in [0, P_provider)")
        analytic_map_univ = (off + analytic_map).long().contiguous()

        # ------------------------------------------------------------------
        # 2)  Build cache, gradient, JTJ operators
        # ------------------------------------------------------------------
        # Optional: a caller can provide an explicit list of already-prepared
        # (x,y[,y_sigma]) batches on the target device. This is used by
        # cluster/sweep methods to (a) avoid repeated host->device copies and
        # (b) guarantee deterministic alignment with any cached baseline
        # predictions.
        data_prepared_batches = kw.get("data_prepared_batches", None)
        baseline_f_total_batches = kw.get("baseline_f_total_batches", None)

        if baseline_f_total_batches is not None and data_prepared_batches is None:
            raise RuntimeError(
                "baseline_f_total_batches requires data_prepared_batches so batches can be aligned reliably."
            )

        opt         = getattr(self, "_parent", None)
        uses_dl = (self.dataloader is not None) and bool(getattr(target_pr, "uses_dataloader", True))
        prepared = None
        if data_prepared_batches is not None:
            # Materialize once; this is typically a small list (e.g. subsampled batches)
            prepared = list(data_prepared_batches)
            if max_batches is not None:
                prepared = prepared[:max_batches]
            batch_iter = prepared
            if baseline_f_total_batches is not None:
                baseline_f_total_batches = list(baseline_f_total_batches)[: len(prepared)]
        else:
            if not uses_dl:
                batch_iter = [(None, None, None)]          # analytic/PDE provider
            else:
                if opt is not None and bool(getattr(opt, "local_cached_parallel_direct_enable", False)):
                    prepared = self.prepared_batches(device, max_batches=max_batches, force_cache=True)
                    batch_iter = prepared
                else:
                    batch_iter = self.batch_iter(device, max_batches=max_batches)

        g_total   = None          # [ny , P_local]  will come from vjp
        ops_total = None          # list[list[JTJ]]
        separable = True
        # Track Schur keep-index (if Schur reduction is requested below)
        _schur_keep_idx = None

        # Robust + heteroskedastic configuration (from the optimizer)
        robust_c    = float(getattr(opt, "robust_c", 1.345))
        eps_small   = float(getattr(opt, "vtiny", 1e-16))
        provider_scale = 1.0
        if (opt is not None) and hasattr(opt, "_distributed_provider_scale"):
            try:
                provider_scale = float(opt._distributed_provider_scale(target_pr, uses_dataloader=uses_dl))
            except Exception:
                provider_scale = 1.0
        param_mask = kw.get("param_mask", None)
        nres_total = 0

        if prepared is not None and need_ops:
            local_out = self._accumulate_local_cached_parallel_direct(
                target_pr,
                prepared,
                device=device,
                segments=segments,
                dimension_map=dimension_map,
                weight=float(weight) * provider_scale,
                param_mask=param_mask,
                baseline_f_total_batches=baseline_f_total_batches,
                opt=opt,
            )
            if local_out is not None:
                g_total, ops_total, separable, param_mask = local_out

        if g_total is None:
            for ib, batch in enumerate(batch_iter):
            # "batch" may already be a prepared (x,y[,y_sigma]) tuple,
            # or an (x, y, y_sigma) triple from batch_iter() / [(None,None,None)].
                if data_prepared_batches is not None:
                    data = batch
                    if isinstance(data, (tuple, list)) and len(data) == 2:
                        data = (data[0], data[1], None)
                else:
                    data = batch

                f_total_baseline = None
                if baseline_f_total_batches is not None:
                    if ib >= len(baseline_f_total_batches):
                        raise RuntimeError("baseline_f_total_batches shorter than data_prepared_batches")
                    f_total_baseline = baseline_f_total_batches[ib]

                cache_in = target_pr.build_cache(data, segments=segments)
                cache    = cache_in.copy()
                cache.update({
                    'inner': cache_in,
                    'adaptor': target_pr,
                    'f': cache_in.get('f'),
                    '_functional_data': data,
                })

                # One-shot provider sanity check: confirms jvp columns align with
                # actual parameter perturbations in the provider's coordinate system.
                self._maybe_validate_provider_jvp_fd(target_pr, data, cache, segments=segments)

                # ------------------------------------------------------------------
                # Frozen-contribution baseline shift (cluster / RAS style)
                # ------------------------------------------------------------------
                if f_total_baseline is not None:
                    f_ext = cache_in.get('f', None)
                    if f_ext is None:
                        f_ext = cache.get('f', None)
                    if f_ext is None:
                        try:
                            x0 = cache.get('x', None)
                            t0 = cache.get('t', None)
                            with torch.no_grad():
                                if t0 is not None and getattr(target_pr, 'time_conditioned', False):
                                    f_ext = target_pr.model(x0, t0)
                                else:
                                    try:
                                        f_ext = target_pr.model(x0, y=cache.get('y', None))
                                    except TypeError:
                                        f_ext = target_pr.model(x0)
                        except Exception as e:
                            raise RuntimeError(
                                "baseline_f_total_batches was provided, but the provider did not expose cache['f'] "
                                "and an explicit forward failed."
                            ) from e

                    y0 = cache.get('y', None)
                    if y0 is None and isinstance(data, (tuple, list)) and len(data) >= 2:
                        y0 = data[1]
                    if y0 is None:
                        raise RuntimeError("baseline_f_total_batches: could not locate target y")

                    cache['y'] = y0 - (f_total_baseline - f_ext)

                r = target_pr.residuals(cache, data, track_grad=True)
                nres  = int(r.numel()) or 1
                nres_total += nres

                robust_kind = _provider_robust_kind(self, target_pr, opt)
                robust_scale_mode = _provider_robust_scale_mode(self, target_pr, opt)
                target_sigma, target_sigma_is_one = _fetch_target_sigma(
                    cache_in,
                    r,
                    opt=opt,
                    robust_scale_mode=robust_scale_mode,
                    return_is_identity=True,
                )
                importance, importance_is_one = _fetch_importance_weights(
                    cache_in,
                    r,
                    return_is_identity=True,
                )
                t = r / target_sigma
                _, w_rb = _rho_and_weight(t, kind=robust_kind, c=robust_c, eps=eps_small)
                W_row = (importance * w_rb / target_sigma.square()).detach()

                row_weight_scalar = None
                use_tensor_weight = False
                if W_row.numel() == 1:
                    row_weight_scalar = float(W_row.item())
                else:
                    w_min = float(W_row.min().item())
                    w_max = float(W_row.max().item())
                    tol = float(getattr(opt, "row_weight_uniform_tol", 1e-10))
                    if abs(w_max - w_min) <= tol * max(1.0, abs(w_max)):
                        row_weight_scalar = 0.5 * (w_min + w_max)
                    else:
                        use_tensor_weight = True

                is_l2 = (robust_kind is None) or (str(robust_kind).lower() in ("", "none", "l2"))
                if not (is_l2 and target_sigma_is_one and importance_is_one):
                    if use_tensor_weight:
                        cache['row_weight'] = W_row
                        cache['sample_weights'] = W_row.detach().contiguous()
                    else:
                        if abs(row_weight_scalar - 1.0) > 1e-12:
                            cache['row_weight_scalar'] = float(row_weight_scalar)

                b = W_row * r
                g_loc = target_pr.vjp(cache, b).squeeze(0)

                param_mask = self._normalize_shared_param_mask(param_mask, g_loc)
                if (isinstance(param_mask, torch.Tensor)
                    and param_mask.dtype == torch.bool
                    and param_mask.numel() == g_loc.shape[-1]):
                    g_loc = g_loc[..., param_mask]

                g_total = g_loc if g_total is None else g_total + g_loc

                if need_ops:
                    ops = self.make_operator(cache, target_pr, target_pr.residuals_lm,
                                            out_dim=None, device=device,
                                            dimension_map=dimension_map,
                                            global_map=global_map,
                                            prefer_dense_diag=bool(kw.get("prefer_dense_diag", False)))

                    if param_mask is not None:
                        sel = torch.nonzero(param_mask, as_tuple=True)[0]
                        ops = [SelectJTJ(op, sel) for op in ops]

                    if ops_total is None:
                        ops_total = [[] for _ in range(len(ops))]
                    for k, op in enumerate(ops):
                        ops_total[k].append(ShiftedJTJ(op, offset=0, P_total=op.shape[0]))

                dm_full = dimension_map
                if dm_full is None:
                    separable_local = False
                else:
                    dm_block = dm_full
                    if isinstance(param_mask, torch.Tensor) and param_mask.dtype == torch.bool:
                        Pm = int(param_mask.numel())
                        if dm_full.numel() == Pm:
                            dm_block = dm_full[param_mask]
                        elif dm_full.numel() % Pm == 0:
                            nstack = dm_full.numel() // Pm
                            dm_block = dm_full.reshape(nstack, Pm)[:, param_mask].reshape(-1)
                    separable_local = torch.all(dm_block != -1)
                separable &= bool(separable_local)

        if g_total is not None and nres_total > 0:
            total_scale = (float(weight) * provider_scale) / self._normalization_denominator(nres_total)
            g_total = total_scale * g_total
            if need_ops and ops_total is not None:
                ops_total = self._scale_shifted_ops(ops_total, total_scale)

        # ── collapse when non-separable: sum *across outputs* into a single P_loc×P_loc operator
        if need_ops and not separable and g_total.dim() > 1:
            ny, P_loc = g_total.shape
            # Sum gradients across outputs; keep parameter dim = P_loc
            g_total = g_total.sum(dim=0, keepdim=True)  # (1, P_loc)
            if not ops_total or any(not lane for lane in ops_total):
                raise RuntimeError(
                    "Non-separable operator assembly produced an empty operator lane."
                )
            lane_sums = [
                SumJTJ([shifted.inner for shifted in lane])
                for lane in ops_total
            ]
            if len(lane_sums) == 1:
                combined = lane_sums[0]
            elif len(lane_sums) == ny:
                combined = SumJTJ(lane_sums)
            else:
                raise RuntimeError(
                    "Non-separable operator assembly expected one coupled lane "
                    f"or {ny} output lanes, got {len(lane_sums)}."
                )
            if combined.shape != (P_loc, P_loc):
                raise RuntimeError(
                    "Non-separable operator width does not match its gradient: "
                    f"operator={combined.shape}, gradient_width={P_loc}."
                )
            ops_total = [[ShiftedJTJ(combined, offset=0, P_total=combined.shape[0])]]

        # ─────────────────────────────────────────────────────────────────
        P_masked_before_schur = int(g_total.shape[-1])

        #  Optional Schur reduction on the *local* subspace
        #    * requires a mask for eliminable (linear) coords
        #    * reduces RHS consistently and (optionally) binds it for recovery
        # -----------------------------------------------------------------
        opt = getattr(self, "_parent", None)
        use_schur          = bool(kw.get("use_schur",          getattr(opt, "use_schur", False)))
        schur_prefer_dense = bool(kw.get("schur_prefer_dense", getattr(opt, "schur_prefer_dense", False)))
        schur_tol          = float(kw.get("schur_inner_tol",   getattr(opt, "schur_inner_tol", 1e-6)))
        schur_maxit        = int(kw.get("schur_inner_maxiter", getattr(opt, "schur_inner_maxiter", 100)))
        lam_LM             = float(kw.get("lam_LM",            getattr(opt, "lam_LM", 0.0)))

        lin_mask = kw.get("linear_mask", None)  # provided by SegmentedAdaptor.blocks
        # allow explicit override (already cropped to param_mask space)
        elim_override = kw.get("schur_eliminate_mask", None)
        if elim_override is not None:
            lin_mask = elim_override
        if need_ops and use_schur and isinstance(lin_mask, torch.Tensor) and lin_mask.numel():
            if lin_mask.dtype != torch.bool:
                raise RuntimeError(
                    "Schur elimination requires a boolean linear_mask / schur_eliminate_mask."
                )

            # Normalise possible stacked masks (e.g. (ny*P,) in block-local OSTP order).
            # The Schur partition is defined on the per-output local parameter vector,
            # so we require the mask to be identical across outputs when stacked.
            P_after  = int(P_masked_before_schur)
            P_before = int(param_mask.numel()) if (isinstance(param_mask, torch.Tensor)
                                                  and param_mask.dtype == torch.bool) else P_after
            ny_mask  = int(g_total.shape[0]) if g_total.dim() > 1 else 1

            if lin_mask.numel() == ny_mask * P_before:
                lm2d = lin_mask.view(ny_mask, P_before)
                if not torch.all(lm2d == lm2d[:1]).item():
                    raise RuntimeError(
                        "linear_mask differs across outputs; Schur reduction expects "
                        "a shared per-output mask."
                    )
                lin_mask = lm2d[0].contiguous()
            elif lin_mask.numel() == ny_mask * P_after:
                lm2d = lin_mask.view(ny_mask, P_after)
                if not torch.all(lm2d == lm2d[:1]).item():
                    raise RuntimeError(
                        "linear_mask differs across outputs; Schur reduction expects "
                        "a shared per-output mask."
                    )
                lin_mask = lm2d[0].contiguous()

            # If lin_mask is still in the pre-param_mask space, crop it now.
            if (isinstance(param_mask, torch.Tensor)
                and param_mask.dtype == torch.bool
                and lin_mask.numel() == param_mask.numel()):
                lin_mask = lin_mask[param_mask]

            if lin_mask.numel() != P_after:
                raise RuntimeError(
                    f"Schur elimination mask length {lin_mask.numel()} does not match "
                    f"local parameter dim {P_after}."
                )

            keep_mask = ~lin_mask
            if bool(keep_mask.any()) and bool(lin_mask.any()):
                keep_idx = torch.nonzero(keep_mask, as_tuple=True)[0]
                elim_idx = torch.nonzero(lin_mask,  as_tuple=True)[0]
                _schur_keep_idx = keep_idx

                if separable:
                    new_ops, new_gs = [], []
                    ny = len(ops_total)
                    for k in range(ny):
                        # union over per-batch contributions for this output
                        A_union = SumJTJ([sh.inner for sh in ops_total[k]])
                        D_union = A_union.diag()
                        S = SchurJTJ(A_union, keep_idx, elim_idx,
                                     D_union=D_union, lam=lam_LM,
                                     prefer_dense=schur_prefer_dense,
                                     inner_tol=schur_tol, inner_maxiter=schur_maxit)
                        # reduced RHS for this output row; also bind for later recovery
                        gk = g_total[k] if g_total.dim() > 1 else g_total
                        S.bind_rhs(gk)
                        gk_red = S.reduced_rhs(gk)
                        new_ops.append([ShiftedJTJ(S, offset=0, P_total=S.shape[0])])
                        new_gs.append(gk_red)
                    g_total  = torch.stack(new_gs, dim=0) if len(new_gs) > 1 else new_gs[0].unsqueeze(0)
                    ops_total= new_ops
                else:
                    # collapsed: ops_total is [[ShiftedJTJ(SumJTJ(...))]]
                    sh      = ops_total[0][0]
                    A_union = sh.inner
                    D_union = A_union.diag()
                    S = SchurJTJ(A_union, keep_idx, elim_idx,
                                 D_union=D_union, lam=lam_LM,
                                 prefer_dense=schur_prefer_dense,
                                 inner_tol=schur_tol, inner_maxiter=schur_maxit)
                    gk = g_total[0] if g_total.dim() > 1 else g_total
                    S.bind_rhs(gk)
                    g_total   = S.reduced_rhs(gk).unsqueeze(0)  # keep (1, P_keep)
                    ops_total = [[ShiftedJTJ(S, offset=0, P_total=S.shape[0])]]

        # put gradient back in 2-D form expected by _blockwise (ny, P_local)
        if g_total is None:
            return None, [], True, None
        if g_total.dim() == 1:
            g_total = g_total.unsqueeze(0)   # ny==1 row for this provider if 1-D
        if ops_total is None:
            ops_total = []

        # # ---- Return analytic_map consistent with g_total’s columns ----------
        # P_loc = int(g_total.shape[-1])
        # amap_out = analytic_map_univ
        # if isinstance(param_mask, torch.Tensor) and amap_out.numel() == param_mask.numel():
        #     amap_out = amap_out[param_mask]
        # if isinstance(_schur_keep_idx, torch.Tensor) and _schur_keep_idx.numel() > 0:
        #     # after Schur reduction we keep only “keep_idx” columns
        #     amap_out = amap_out[_schur_keep_idx]
        # if int(amap_out.numel()) != P_loc:
        #     raise RuntimeError(
        #         f"[ResidualsModule.accumulate] analytic_map size {int(amap_out.numel())} "
        #         f"does not match local gradient size {P_loc} after masking/reduction."
        #     )
        # return g_total, ops_total, separable, amap_out

        # ---- Return analytic_map consistent with g_total's columns ----------
        P_loc = int(g_total.shape[-1])
        ny    = int(g_total.shape[0]) if g_total.dim() > 1 else 1
        amap_out = analytic_map_univ

        # Apply param_mask to the mapping (supports stacked maps of shape (ny*P,)).
        if isinstance(param_mask, torch.Tensor) and param_mask.dtype == torch.bool:
            P_full = int(param_mask.numel())
            L = int(amap_out.numel())

            # Debug output: trace analytic_map masking
            if os.environ.get("NESTYNET_DEBUG_MASK"):
                print(f"[ACCUM] analytic_map BEFORE mask: min={amap_out.min().item()}, max={amap_out.max().item()}, len={amap_out.numel()}", file=sys.stderr)
                print(f"[ACCUM] param_mask: {param_mask.sum().item()}/{param_mask.numel()} True", file=sys.stderr)

            if L == P_full:
                amap_out = amap_out[param_mask]
            elif L % P_full == 0:
                nstack = L // P_full
                amap_out = amap_out.reshape(nstack, P_full)[:, param_mask].reshape(-1)

            # Debug output: trace analytic_map after masking
            if os.environ.get("NESTYNET_DEBUG_MASK"):
                print(f"[ACCUM] analytic_map AFTER mask: min={amap_out.min().item()}, max={amap_out.max().item()}, len={amap_out.numel()}", file=sys.stderr)

        # Apply Schur reduction keep indices (in the param-masked space).
        if isinstance(_schur_keep_idx, torch.Tensor) and _schur_keep_idx.numel():
            P_masked = int(P_masked_before_schur)
            L = int(amap_out.numel())
            if L == P_masked:
                amap_out = amap_out[_schur_keep_idx]
            elif L % P_masked == 0:
                nstack = L // P_masked
                amap_out = amap_out.reshape(nstack, P_masked)[:, _schur_keep_idx].reshape(-1)

        # Final consistency check: either per-output (P_loc,) or stacked (ny*P_loc,).
        amap_len = int(amap_out.numel())
        if not (amap_len == P_loc or amap_len == ny * P_loc):
            # If outputs were collapsed but the map is stacked with identical rows, collapse it too.
            if ny == 1 and amap_len % P_loc == 0:
                nstack = amap_len // P_loc
                amap2d = amap_out.reshape(nstack, P_loc)
                if torch.all(amap2d == amap2d[:1]).item():
                    amap_out = amap2d[0].contiguous()
                    amap_len = int(amap_out.numel())
            if not (amap_len == P_loc or amap_len == ny * P_loc):
                raise RuntimeError(
                    f"analytic_map columns mismatch after masking: amap_out has {amap_len} entries, "
                    f"but expected {P_loc} (or {ny}×{P_loc})."
                )

        return g_total, ops_total, separable, amap_out

    @torch.no_grad()
    def eval_batch(
        self,
        p_vec: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        y_sigma: torch.Tensor | None = None,
        *,
        return_residuals: bool = True,
        track_grad: bool = False,
    ) -> torch.Tensor:
        """
        Evaluate this module on a *single* batch.

        Parameters
        ----------
        p_vec
            Flattened parameter vector (as used in the optimiser).
        x, y
            Batch tensors exactly as produced by the loader.  ``y`` can be
            *None* if we only want the model outputs.
        return_residuals
            ``True`` -> return residuals  (y - ŷ)
            ``False`` -> return predictions ŷ
        track_grad
            Whether to keep the computation graph.

        Returns
        -------
        torch.Tensor
            Shape (batch, Σ R_i) - either residuals or predictions.
        """
        # 1) copy parameters into live nn.Module & providers
        self._parent._copy_into_params(self._parent.params, p_vec)
        for pr in self.providers:
            _refresh_NestyNet_params(pr, p_vec)

        # 2) normalise batch the same way _fun_residuals does
        x_b, y_b, y_sigma_b = self.get_data_batch((x, y, y_sigma), self.device)

        parts = []
        for pr in self.providers:
            cache = pr.build_cache((x_b, y_b, y_sigma_b))
            f     = cache.get("y_hat", None) or pr.forward(x_b)  # ŷ

            if return_residuals:
                if y_b is None:
                    raise ValueError("Need y to compute residuals.")
                r = y_b - f
                parts.append(r.reshape(r.shape[0], -1))
            else:
                parts.append(f.reshape(f.shape[0], -1))

        return torch.cat(parts, dim=1)         # (B, ΣR_i or Σŷ_i)

# Per-provider-class static signature memo for the loss-only build_cache fast path.
_LOSS_ONLY_CACHE_KW_SUPPORT: Dict[type, bool] = {}
# Per-provider-instance runtime rejection memo.  Some wrappers expose **kwargs
# statically, but only some wrapped providers can actually build loss-only caches.
_LOSS_ONLY_CACHE_RUNTIME_UNSUPPORTED = weakref.WeakKeyDictionary()
_LOSS_ONLY_CACHE_RUNTIME_REJECTION_EXC: Dict[type, str] = {}


def _loss_only_runtime_unsupported(pr) -> bool:
    try:
        return bool(_LOSS_ONLY_CACHE_RUNTIME_UNSUPPORTED.get(pr, False))
    except TypeError:
        return bool(getattr(pr, "_nestynet_loss_only_runtime_unsupported", False))


def _mark_loss_only_runtime_unsupported(pr, exc: Exception) -> None:
    _LOSS_ONLY_CACHE_RUNTIME_REJECTION_EXC[type(pr)] = type(exc).__name__
    try:
        _LOSS_ONLY_CACHE_RUNTIME_UNSUPPORTED[pr] = True
    except TypeError:
        try:
            setattr(pr, "_nestynet_loss_only_runtime_unsupported", True)
        except Exception:
            pass


def _build_cache_loss_only(pr, data):
    """Build a provider cache for a pure loss evaluation.

    Providers whose ``build_cache`` accepts ``need_derivatives`` (directly or
    via ``**kwargs``) are asked to skip derivative-only tensors.  Static keyword
    support is memoized per provider class; runtime rejection of loss-only cache
    semantics is memoized per provider instance so one wrapper instance cannot
    disable the fast path for every instance of the same wrapper class.
    """
    cls = type(pr)
    supported = _LOSS_ONLY_CACHE_KW_SUPPORT.get(cls)
    if supported is None:
        try:
            params = inspect.signature(pr.build_cache).parameters
            supported = "need_derivatives" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            supported = False
        _LOSS_ONLY_CACHE_KW_SUPPORT[cls] = supported
    if supported and not _loss_only_runtime_unsupported(pr):
        try:
            return pr.build_cache(data, need_derivatives=False)
        except Exception as exc:
            # Some adaptor wrappers accept arbitrary **kwargs but do not
            # actually implement loss-only cache semantics for every nested
            # provider.  Retry with the full cache and memoize the fallback so
            # this compatibility path is paid only once for this provider.
            _mark_loss_only_runtime_unsupported(pr, exc)
    return pr.build_cache(data)


def compute_total_loss(
    residual_modules: Sequence[ResidualsModule],
    dtype: torch.dtype,
    device: torch.device,
    *, temperature: float = 0.0,
    max_batches: int | None = None,
    early_stop_above: float | None = None,
) -> torch.Tensor:
    """
    Return ``f_sq`` for the configured residual modules.

    For ``ResidualsModule(normalization="mean")`` this is

        ``f_sq = 2 * sum_m w_m * mean_i rho(t_i)``

    while for ``normalization="sum"`` it is

        ``f_sq = 2 * sum_m w_m * sum_i rho(t_i)``.

    Here each optional provider cache weight ``a_i = importance_weights[i]``
    multiplies ``rho(t_i)``, ``t_i = r_i / sigma_i``, and ``rho`` depends on
    robust settings. This keeps ``phi = 0.5 * f_sq`` consistent with the
    weighted Gauss-Newton system and LM acceptance / backtracking logic.

    residual_modules is a collection of :class:`ResidualsModule` objects.

    Works for mixed analytic / autograd providers and for both empirical-data
    and analytic-PDE modules.

    If `temperature > 0`, apply a uniform weight scale w -> w/(1+temperature)
    to mimic observation noise inflation.

    Parameters
    ----------
    residual_modules :
        Iterable of residual-module instances contributing to the global loss.
    dtype :
        Desired floating-point precision of the output tensor.
    device :
        Target device on which the accumulation is performed.
    max_batches :
        Optional cap on the number of dataloader batches per module/provider.
        ``None`` uses the full dataloader (legacy behavior).
    early_stop_above :
        Optional rejection threshold for short-circuit evaluation. When finite
        and all module weights are non-negative, accumulation may stop early
        once the partial objective exceeds this bound. Disabled in distributed
        mode to keep collectives aligned across ranks.

    Returns
    -------
    torch.Tensor
        A zero-dimensional tensor on *device* holding the total loss.
    """
    # Losses must be real-valued even when residuals/params are complex.
    dtype = get_real_dtype(dtype)
    total = torch.tensor(0.0, dtype=dtype, device=device)
    inf_tensor = torch.as_tensor(float("inf"), dtype=dtype, device=device)

    # Optimizer (for robust settings)
    opt         = getattr(residual_modules[0], "_parent", None) if residual_modules else None
    robust_c    = float(getattr(opt, "robust_c", 1.345)) if opt is not None else 1.345
    eps_small   = float(getattr(opt, "vtiny", 1e-16)) if opt is not None else 1e-16
    if (opt is not None) and hasattr(opt, "_distributed_is_initialized"):
        try:
            dist_active = bool(opt._distributed_is_initialized())
        except Exception:
            dist_active = False
    else:
        try:
            dist_active = bool(torch.distributed.is_available() and torch.distributed.is_initialized())
        except Exception:
            dist_active = False

    use_early_stop = False
    threshold_tensor: torch.Tensor | None = None
    if early_stop_above is not None:
        if (opt is not None) and hasattr(opt, "_acceptance_early_stop_runtime_enabled"):
            try:
                early_stop_runtime = bool(opt._acceptance_early_stop_runtime_enabled(early_stop_above))
            except Exception:
                early_stop_runtime = (not dist_active)
        else:
            early_stop_runtime = (not dist_active)
    else:
        early_stop_runtime = False
    if early_stop_runtime:
        try:
            threshold_v = float(early_stop_above)
        except Exception:
            threshold_v = float("nan")
        if math.isfinite(threshold_v):
            nonneg_weights = True
            for rm in residual_modules:
                try:
                    w_rm = float(getattr(rm, "weight", 1.0))
                except Exception:
                    nonneg_weights = False
                    break
                if (not math.isfinite(w_rm)) or (w_rm < 0.0):
                    nonneg_weights = False
                    break
            if nonneg_weights:
                use_early_stop = True
                threshold_tensor = torch.as_tensor(threshold_v, dtype=dtype, device=device)

    def _reject_step() -> torch.Tensor:
        # Signal to the LM acceptance logic that this candidate is invalid.
        return inf_tensor

    def _note_early_stop() -> None:
        if opt is None:
            return
        st = getattr(opt, "state", None)
        if not isinstance(st, dict):
            return
        st["acceptance_early_stop_hits_iter"] = 1 + int(st.get("acceptance_early_stop_hits_iter", 0))
        st["acceptance_early_stop_hits_total"] = 1 + int(st.get("acceptance_early_stop_hits_total", 0))

    reorder_active = False
    reorder_decay = 0.85
    reorder_alpha = 0.15
    score_ema: dict[tuple[int, int], float] | None = None
    if use_early_stop and (opt is not None) and bool(getattr(opt, "acceptance_eval_reorder_enable", True)):
        reorder_active = True
        try:
            d = float(getattr(opt, "acceptance_eval_reorder_decay", 0.85))
            if math.isfinite(d):
                reorder_decay = min(max(d, 0.0), 0.9999)
        except Exception:
            pass
        reorder_alpha = 1.0 - reorder_decay
        score_ema = getattr(opt, "_acceptance_unit_score_ema", None)
        if score_ema is None:
            score_ema = {}
            setattr(opt, "_acceptance_unit_score_ema", score_ema)

    def _update_unit_score(unit_key: tuple[int, int], contrib_value: float) -> None:
        if (not reorder_active) or (score_ema is None):
            return
        if not math.isfinite(contrib_value):
            return
        contrib_nonneg = max(0.0, float(contrib_value))
        prev = float(score_ema.get(unit_key, contrib_nonneg))
        score_ema[unit_key] = reorder_decay * prev + reorder_alpha * contrib_nonneg

    # Build evaluation units once so we can optionally reorder them for early-stop efficiency.
    eval_units: list[tuple[tuple[int, int], ResidualsModule, LAProvider, bool, torch.Tensor, float]] = []
    original_keys: list[tuple[int, int]] = []
    for rm in residual_modules:
        for pr in rm.providers:
            unit_key = (int(id(rm)), int(id(pr)))
            original_keys.append(unit_key)
            w_rm = float(getattr(rm, "weight", 1.0))
            use_dl = (rm.dataloader is not None) and bool(getattr(pr, "uses_dataloader", True))
            provider_scale = 1.0
            if (opt is not None) and hasattr(opt, "_distributed_provider_scale"):
                try:
                    provider_scale = float(opt._distributed_provider_scale(pr, uses_dataloader=use_dl))
                except Exception:
                    provider_scale = 1.0
            temp_scale = _provider_temperature_scale(rm, pr, float(temperature))
            w_mod = torch.as_tensor(w_rm * provider_scale * temp_scale, dtype=dtype, device=device)
            eval_units.append((unit_key, rm, pr, use_dl, w_mod, abs(w_rm * provider_scale)))

    if reorder_active and len(eval_units) > 1:
        assert score_ema is not None
        eval_units.sort(key=lambda u: float(score_ema.get(u[0], u[5])), reverse=True)
        if [u[0] for u in eval_units] != original_keys:
            st = getattr(opt, "state", None)
            if isinstance(st, dict):
                st["acceptance_eval_reorder_changed_iter"] = 1 + int(st.get("acceptance_eval_reorder_changed_iter", 0))
                st["acceptance_eval_reorder_changed_total"] = 1 + int(st.get("acceptance_eval_reorder_changed_total", 0))

    for unit_key, rm, pr, use_dl, w_mod, _ in eval_units:
        normalization = str(getattr(rm, "normalization", "mean") or "mean").strip().lower()
        if normalization not in {"mean", "sum"}:
            raise ValueError(f"Unknown residual normalization '{normalization}'")
        if use_dl:
            # Accumulate either a true dataset-wide mean or a true sum of rho.
            sum_rho = torch.zeros((), dtype=dtype, device=device)
            n_total = 0

            local_parallel_loss = (
                (opt is not None)
                and bool(getattr(opt, "local_cached_parallel_direct_enable", False))
                and (not use_early_stop)
                and (not dist_active)
            )
            batch_source = None
            if local_parallel_loss:
                try:
                    prepared = rm.prepared_batches(device, max_batches=max_batches, force_cache=True)
                except Exception:
                    prepared = None
                min_batches = int(getattr(opt, "local_cached_parallel_direct_min_batches", 2) or 2)
                if prepared is not None and len(prepared) >= max(1, min_batches):
                    batch_source = prepared

            def _rho_for_batch(data):
                x, y, y_sigma = data
                # Build & evaluate residuals robustly; any failure => reject this step.
                try:
                    full_data = (x, y, y_sigma)
                    cache = _build_cache_loss_only(pr, full_data)
                    r = pr.residuals(cache, full_data)
                except Exception:
                    return False, inf_tensor, 0
                if not complex_isfinite(r).all():
                    return False, inf_tensor, 0

                robust_kind = _provider_robust_kind(rm, pr, opt)
                robust_scale_mode = _provider_robust_scale_mode(rm, pr, opt)
                target_sigma = _fetch_target_sigma(cache, r, opt=opt, robust_scale_mode=robust_scale_mode)
                importance = _fetch_importance_weights(cache, r)
                t = r / target_sigma
                rho, _ = _rho_and_weight(t, kind=robust_kind, c=robust_c, eps=eps_small)
                return True, (importance * rho).detach().to(dtype).sum(), int(rho.numel())

            if batch_source is not None:
                workers = ResidualsModule._local_cached_parallel_worker_count(opt, len(batch_source))
                try:
                    if workers <= 1:
                        results = [_rho_for_batch(data) for data in batch_source]
                    else:
                        with ThreadPoolExecutor(max_workers=workers) as ex:
                            results = list(ex.map(_rho_for_batch, batch_source))
                except Exception:
                    results = None
                if results is not None and all(ok for ok, _, _ in results):
                    for _, rho_sum, n_res in results:
                        sum_rho = sum_rho + rho_sum
                        n_total += int(n_res)
                    if opt is not None and isinstance(getattr(opt, "state", None), dict):
                        opt.state["local_cached_parallel_loss_last_mode"] = "active"
                        opt.state["local_cached_parallel_loss_last_batches"] = int(len(batch_source))
                        opt.state["local_cached_parallel_loss_last_workers"] = int(workers)
                else:
                    return _reject_step()
            else:
                batch_count = 0
                for data in rm.batch_iter(device, max_batches=max_batches):
                    ok, rho_sum, n_res = _rho_for_batch(data)
                    if not ok:
                        return _reject_step()
                    sum_rho = sum_rho + rho_sum
                    n_total += int(n_res)
                    batch_count += 1
                if opt is not None and isinstance(getattr(opt, "state", None), dict):
                    opt.state["local_cached_parallel_loss_last_mode"] = "serial"
                    opt.state["local_cached_parallel_loss_last_batches"] = int(batch_count)
                    opt.state["local_cached_parallel_loss_last_workers"] = 0

            if n_total > 0:
                if normalization == "sum":
                    contrib = w_mod * (2.0 * sum_rho)
                else:
                    contrib = w_mod * (2.0 * (sum_rho / n_total))
                total = total + contrib
                _update_unit_score(unit_key, float(contrib.detach().item()))
                if use_early_stop and bool((total > threshold_tensor).item()):
                    _note_early_stop()
                    return total

        else:                               # analytic / PDE (or providers that don't use the dataloader)
            try:
                cache = pr.build_cache((None, None))
                r = pr.residuals(cache, None)
            except Exception:
                return _reject_step()
            if not complex_isfinite(r).all():
                return _reject_step()

            robust_kind = _provider_robust_kind(rm, pr, opt)
            robust_scale_mode = _provider_robust_scale_mode(rm, pr, opt)
            target_sigma = _fetch_target_sigma(cache, r, opt=opt, robust_scale_mode=robust_scale_mode)
            importance = _fetch_importance_weights(cache, r)
            t = r / target_sigma
            rho, _ = _rho_and_weight(t, kind=robust_kind, c=robust_c, eps=eps_small)
            rho = importance * rho

            if normalization == "sum":
                contrib = w_mod * (2.0 * rho.sum())
            else:
                contrib = w_mod * (2.0 * rho.mean())
            total = total + contrib
            _update_unit_score(unit_key, float(contrib.detach().item()))
            if use_early_stop and bool((total > threshold_tensor).item()):
                _note_early_stop()
                return total

    if dist_active:
        torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
    return total
