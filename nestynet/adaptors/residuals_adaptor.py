# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Residual Transform Adaptor
==========================

This module provides a general framework for transforming residuals in a
chain-rule correct manner for use with Levenberg-Marquardt optimization.

The key abstraction is the `ResidualTransform` protocol, which defines:
- How to compute residuals from (y_true, f_pred)
- How to propagate JVP/VJP through the residual transform

This is more general than elementwise transforms (like log, asinh) because:
1. The output dimension can differ from the input dimension (e.g., 6 → 9 for cos/sin)
2. The Jacobian can be non-diagonal (coupled outputs)

Example Usage
-------------
>>> # Create a cos/sin residual transform for angles
>>> class AngleResidualTransform(ResidualTransform):
...     def residuals(self, y, f):
...         return torch.cat([torch.cos(y) - torch.cos(f),
...                          torch.sin(y) - torch.sin(f)], -1)
...     def jvp(self, f, df, out_dim=None):
...         # d(cos(f))/df = -sin(f), d(sin(f))/df = cos(f)
...         return torch.cat([torch.sin(f) * df, -torch.cos(f) * df], -1)
...     @property
...     def n_outputs(self): return 6  # 3 cos + 3 sin from 3 angles
>>>
>>> adaptor = ResidualTransformAdaptor(base_provider, AngleResidualTransform())
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch
from torch import Tensor

from nestynet.adaptors._protocols import LAProvider

# ---------------------------------------------------------------------------
# ResidualTransform Protocol
# ---------------------------------------------------------------------------

class ResidualTransform(ABC):
    """
    Abstract base class for residual transforms.

    A residual transform defines how to compute residuals r = g(y, f) from
    targets y and predictions f, and how to propagate derivatives through
    the transform for LM optimization.

    The key property is that the transform can change dimensions:
    - Input: f with shape (..., O_in)
    - Output: r with shape (..., O_out) where O_out may differ from O_in

    Subclasses must implement:
    - `residuals(y, f)`: compute r = g(y, f)
    - `jvp(cache, df, out_dim)`: compute ∂g/∂f · df for a given output
    - `vjp(cache, w, out_dim)`: compute (∂g/∂f)^T · w for a given output
    - `n_outputs`: the number of output residual channels
    """

    @abstractmethod
    def residuals(self, y: Tensor, f: Tensor) -> Tensor:
        """
        Compute residuals from targets and predictions.

        Parameters
        ----------
        y : Tensor
            Target values, shape (B, O_in) or (B, ..., O_in)
        f : Tensor
            Predicted values, same shape as y

        Returns
        -------
        Tensor
            Residuals, shape (B, O_out) where O_out = self.n_outputs
        """
        ...

    @abstractmethod
    def build_cache(self, y: Tensor, f: Tensor) -> Dict[str, Any]:
        """
        Build a cache for efficient JVP/VJP computation.

        This is called once per batch and should store any quantities
        needed for jvp/vjp that would otherwise be recomputed.

        Parameters
        ----------
        y : Tensor
            Target values
        f : Tensor
            Predicted values

        Returns
        -------
        dict
            Cache containing precomputed quantities
        """
        ...

    @abstractmethod
    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute JVP through the residual transform: (∂g/∂f) · df

        For residuals r = g(y, f) where only f depends on parameters,
        the chain rule gives: dr/dθ = (∂g/∂f) · (df/dθ)

        Parameters
        ----------
        cache : dict
            Cache from build_cache containing f, y, and precomputed values
        df : Tensor
            Tangent vector df/dθ · v, shape (B, O_in) for one parameter direction
        out_dim : int or None
            If not None, compute only the out_dim-th output's JVP

        Returns
        -------
        Tensor
            JVP result, shape (B, O_out) if out_dim is None, else (B,)
        """
        ...

    @abstractmethod
    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute VJP through the residual transform: (∂g/∂f)^T · w

        For residuals r = g(y, f), the VJP is: (dr/dθ)^T w = (df/dθ)^T (∂g/∂f)^T w

        Parameters
        ----------
        cache : dict
            Cache from build_cache
        w : Tensor
            Cotangent vector, shape (B, O_out) or (B,) if out_dim specified
        out_dim : int or None
            If not None, w corresponds only to the out_dim-th output

        Returns
        -------
        Tensor
            VJP result in f-space, shape (B, O_in)
        """
        ...

    @property
    @abstractmethod
    def n_outputs(self) -> int:
        """Number of output residual channels."""
        ...


# ---------------------------------------------------------------------------
# Common Residual Transforms
# ---------------------------------------------------------------------------

class IdentityResidualTransform(ResidualTransform):
    """
    Identity transform: r = y - f

    This is the standard least-squares residual with no transformation.
    """

    def __init__(self, n_out: int):
        self._n_out = n_out

    def residuals(self, y: Tensor, f: Tensor) -> Tensor:
        return y - f

    def build_cache(self, y: Tensor, f: Tensor) -> Dict[str, Any]:
        return {"y": y, "f": f}

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        # r = y - f => dr/df = -I => jvp = -df
        if out_dim is None:
            return -df
        return -df[..., out_dim]

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        # (dr/df)^T w = -w
        if out_dim is None:
            return -w
        # w is (B,), need to scatter to (B, O_in)
        f = cache["f"]
        result = torch.zeros_like(f)
        result[..., out_dim] = -w
        return result

    @property
    def n_outputs(self) -> int:
        return self._n_out


class ElementwiseResidualTransform(ResidualTransform):
    """
    Elementwise transform: r_i = t(y_i) - t(f_i) for some scalar function t.

    The Jacobian is diagonal: (∂r/∂f)_ii = -t'(f_i)

    This is equivalent to TransformedTargetAdaptor but expressed as a
    ResidualTransform for consistency.
    """

    def __init__(self, n_out: int, t_func, t_prime_func):
        """
        Parameters
        ----------
        n_out : int
            Number of output channels
        t_func : callable
            The transform t(z)
        t_prime_func : callable
            The derivative t'(z)
        """
        self._n_out = n_out
        self.t = t_func
        self.t_prime = t_prime_func

    def residuals(self, y: Tensor, f: Tensor) -> Tensor:
        return self.t(y) - self.t(f)

    def build_cache(self, y: Tensor, f: Tensor) -> Dict[str, Any]:
        return {"y": y, "f": f, "t_prime_f": self.t_prime(f)}

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        # r = t(y) - t(f) => dr/df = -t'(f) (diagonal)
        tp = cache["t_prime_f"]
        if out_dim is None:
            if df.ndim == 2:
                return -tp * df
            if df.ndim == 3:
                return -tp.unsqueeze(1) * df
            raise ValueError(f"ElementwiseResidualTransform.jvp expected df ndim 2 or 3, got {df.ndim}")
        tpk = tp[..., out_dim]
        dfk = df[..., out_dim]
        if dfk.ndim == 1:
            return -tpk * dfk
        if dfk.ndim == 2:
            return -tpk.unsqueeze(1) * dfk
        raise ValueError(f"ElementwiseResidualTransform.jvp expected sliced df ndim 1 or 2, got {dfk.ndim}")

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        # (dr/df)^T w = -t'(f) * w (elementwise for diagonal Jacobian)
        tp = cache["t_prime_f"]
        if out_dim is None:
            return -tp * w
        # w is (B,), scatter to (B, O_in)
        result = torch.zeros_like(cache["f"])
        result[..., out_dim] = -tp[..., out_dim] * w
        return result

    @property
    def n_outputs(self) -> int:
        return self._n_out


class CosSinResidualTransform(ResidualTransform):
    """
    Cos/Sin residual transform for angular variables.

    For N angular inputs, produces 2N residuals:
        r = [cos(y) - cos(f), sin(y) - sin(f)]

    This is useful for action-angle variables where the angles are periodic.
    """

    def __init__(self, n_angles: int):
        self._n_angles = n_angles

    def residuals(self, y: Tensor, f: Tensor) -> Tensor:
        r_cos = torch.cos(y) - torch.cos(f)
        r_sin = torch.sin(y) - torch.sin(f)
        return torch.cat([r_cos, r_sin], dim=-1)

    def build_cache(self, y: Tensor, f: Tensor) -> Dict[str, Any]:
        return {
            "y": y,
            "f": f,
            "sin_f": torch.sin(f),
            "cos_f": torch.cos(f),
        }

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        # r_cos = cos(y) - cos(f) => dr_cos/df = sin(f)
        # r_sin = sin(y) - sin(f) => dr_sin/df = -cos(f)
        sin_f = cache["sin_f"]
        cos_f = cache["cos_f"]
        N = self._n_angles

        if out_dim is None:
            if df.ndim == 2:
                jvp_cos = sin_f * df   # (B, N)
                jvp_sin = -cos_f * df  # (B, N)
                return torch.cat([jvp_cos, jvp_sin], dim=-1)
            if df.ndim == 3:
                jvp_cos = sin_f.unsqueeze(1) * df   # (B, P, N)
                jvp_sin = -cos_f.unsqueeze(1) * df  # (B, P, N)
                return torch.cat([jvp_cos, jvp_sin], dim=-1)
            raise ValueError(f"CosSinResidualTransform.jvp expected df ndim 2 or 3, got {df.ndim}")

        if out_dim < N:
            # cos channel
            s = sin_f[..., out_dim]
            d = df[..., out_dim]
            if d.ndim == 1:
                return s * d
            if d.ndim == 2:
                return s.unsqueeze(1) * d
            raise ValueError(f"CosSinResidualTransform.jvp expected sliced df ndim 1 or 2, got {d.ndim}")
        else:
            # sin channel
            k = out_dim - N
            c = cos_f[..., k]
            d = df[..., k]
            if d.ndim == 1:
                return -c * d
            if d.ndim == 2:
                return -c.unsqueeze(1) * d
            raise ValueError(f"CosSinResidualTransform.jvp expected sliced df ndim 1 or 2, got {d.ndim}")

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        sin_f = cache["sin_f"]
        cos_f = cache["cos_f"]
        N = self._n_angles

        if out_dim is None:
            # w has shape (B, 2N)
            w_cos = w[..., :N]
            w_sin = w[..., N:]
            # (dr/df)^T @ [w_cos; w_sin] = sin(f)*w_cos - cos(f)*w_sin
            return sin_f * w_cos - cos_f * w_sin

        # w is (B,) for a single output
        result = torch.zeros_like(cache["f"])
        if out_dim < N:
            result[..., out_dim] = sin_f[..., out_dim] * w
        else:
            k = out_dim - N
            result[..., k] = -cos_f[..., k] * w
        return result

    @property
    def n_outputs(self) -> int:
        return 2 * self._n_angles


class ConcatenatedResidualTransform(ResidualTransform):
    """
    Concatenate multiple residual transforms.

    This is useful when you have different types of residuals for different
    parts of the output, e.g., cos/sin for angles + identity for actions.

    Example
    -------
    >>> # 3 angles -> cos/sin, 3 actions -> identity
    >>> transform = ConcatenatedResidualTransform([
    ...     (slice(0, 3), CosSinResidualTransform(3)),  # angles: 3 -> 6
    ...     (slice(3, 6), IdentityResidualTransform(3)),  # actions: 3 -> 3
    ... ])
    >>> # Total: 6 inputs -> 9 outputs
    """

    def __init__(self, transforms: list):
        """
        Parameters
        ----------
        transforms : list of (slice, ResidualTransform) tuples
            Each tuple specifies which input columns to use and which transform
            to apply. Transforms are applied in order and outputs are concatenated.
        """
        self._transforms = transforms
        self._n_out = sum(t.n_outputs for _, t in transforms)

    def residuals(self, y: Tensor, f: Tensor) -> Tensor:
        parts = []
        for sl, transform in self._transforms:
            parts.append(transform.residuals(y[..., sl], f[..., sl]))
        return torch.cat(parts, dim=-1)

    def build_cache(self, y: Tensor, f: Tensor) -> Dict[str, Any]:
        caches = []
        for sl, transform in self._transforms:
            caches.append(transform.build_cache(y[..., sl], f[..., sl]))
        return {"y": y, "f": f, "sub_caches": caches}

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        sub_caches = cache["sub_caches"]

        if out_dim is None:
            parts = []
            for (sl, transform), sub_cache in zip(self._transforms, sub_caches):
                parts.append(transform.jvp(sub_cache, df[..., sl], None))
            return torch.cat(parts, dim=-1)

        # Find which transform owns this output
        offset = 0
        for (sl, transform), sub_cache in zip(self._transforms, sub_caches):
            n_out = transform.n_outputs
            if out_dim < offset + n_out:
                return transform.jvp(sub_cache, df[..., sl], out_dim - offset)
            offset += n_out
        raise IndexError(f"out_dim {out_dim} out of range")

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        sub_caches = cache["sub_caches"]
        f = cache["f"]

        if out_dim is None:
            # w has shape (B, total_outputs)
            result = torch.zeros_like(f)
            w_offset = 0
            for (sl, transform), sub_cache in zip(self._transforms, sub_caches):
                n_out = transform.n_outputs
                w_slice = w[..., w_offset:w_offset + n_out]
                result[..., sl] = transform.vjp(sub_cache, w_slice, None)
                w_offset += n_out
            return result

        # Find which transform owns this output
        offset = 0
        result = torch.zeros_like(f)
        for (sl, transform), sub_cache in zip(self._transforms, sub_caches):
            n_out = transform.n_outputs
            if out_dim < offset + n_out:
                sub_vjp = transform.vjp(sub_cache, w, out_dim - offset)
                # sub_vjp is for the slice, scatter back to full
                if sub_vjp.shape == f[..., sl].shape:
                    result[..., sl] = sub_vjp
                else:
                    # Handle case where vjp returns just the affected column
                    result[..., sl] = sub_vjp
                return result
            offset += n_out
        raise IndexError(f"out_dim {out_dim} out of range")

    @property
    def n_outputs(self) -> int:
        return self._n_out


# ---------------------------------------------------------------------------
# ResidualTransformAdaptor
# ---------------------------------------------------------------------------

class ResidualTransformAdaptor(torch.nn.Module, LAProvider):
    """
    Wrap an LAProvider with a general residual transform.

    This adaptor applies a ResidualTransform to convert the standard
    (y - f) residuals into transformed residuals r = g(y, f), while
    maintaining chain-rule correct JVP/VJP for LM optimization.

    Unlike elementwise transforms (log, asinh), this supports:
    - Output dimension changes (e.g., 3 angles -> 6 cos/sin residuals)
    - Non-diagonal Jacobians (coupled outputs)

    Parameters
    ----------
    provider : LAProvider
        The underlying provider (e.g., SegmentedAdaptor)
    transform : ResidualTransform
        The residual transform to apply
    preserve_owner : bool
        If True, keep the child's block owner for parameter attribution
    """

    def __init__(
        self,
        provider: torch.nn.Module,
        transform: ResidualTransform,
        *,
        preserve_owner: bool = True,
    ):
        super().__init__()
        self.provider = provider
        self.transform = transform
        self.preserve_owner = preserve_owner
        self.uses_dataloader = True
        self._provider_n_outputs = self._infer_provider_n_outputs()

        # Verify provider has required methods
        for need in ("jvp", "vjp"):
            if not hasattr(self.provider, need) or not callable(getattr(self.provider, need)):
                raise TypeError(
                    f"ResidualTransformAdaptor expects a provider with {need} method"
                )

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
        """Build cache with both provider cache and transform cache."""
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")

        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None

        # Build provider cache
        provider_cache = self.provider.build_cache((x, y, y_sigma), **kw)

        # Get predictions from provider cache
        f = provider_cache.get("f", None)
        if f is None:
            # Fallback: compute forward pass
            f = self.provider(x)

        # Build transform cache
        transform_cache = self.transform.build_cache(y, f)

        provider_O = int(provider_cache.get("O", self._provider_n_outputs or f.shape[-1]))
        transformed_O = int(self.transform.n_outputs)
        output_dim_changed = (provider_O != transformed_O)

        # Combine caches
        return {
            "provider": provider_cache,
            "transform": transform_cache,
            "x": x,
            "y": y,
            "y_sigma": y_sigma,
            "f": f,
            "O": transformed_O,
            # If the transform changes output count (e.g. 3 -> 5), disable
            # segmented per-output partitioning and operate on one full block.
            "S": 1 if output_dim_changed else provider_cache.get("S", 1),
            "Pseg": self.num_parameters() if output_dim_changed else provider_cache.get("Pseg", self.num_parameters()),
            "SegmentedModel": False if output_dim_changed else provider_cache.get("SegmentedModel", False),
            "_output_dim_changed": output_dim_changed,
        }

    # ---- Residuals ----
    def residuals(self, cache, data=None, *, track_grad: bool = False):
        # Reuse cache["f"] when available to avoid double forward pass
        # (especially important for implicit solve providers where forward is expensive)
        if cache is not None and cache.get("f", None) is not None:
            y = cache["y"]
            f = cache["f"]
        else:
            x, y = (cache["x"], cache["y"]) if data is None else (data[0], data[1])
            with torch.set_grad_enabled(track_grad):
                f = self.provider(x)

        r = self.transform.residuals(y, f)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad: bool = False):
        """Residuals for LM trial step."""
        x, y = data[0], data[1]
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = self.transform.residuals(y, f)
        return r if track_grad else r.detach()

    # ---- JVP/VJP with chain rule ----
    def jvp(self, cache, v: Tensor, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute JVP through the composed transform.

        For r = g(y, f(x;θ)), the chain rule gives:
            dr/dθ · v = (∂g/∂f) · (df/dθ · v)

        The provider's jvp returns -(df/dθ · v) in residual convention,
        so we apply the transform's jvp to the negated result.
        """
        provider_cache = cache["provider"]
        transform_cache = cache["transform"]
        output_dim_changed = bool(cache.get("_output_dim_changed", False))

        if out_dim is None or output_dim_changed:
            # Provider JVP gives -(df/dθ · v)
            df_neg = self.provider.jvp(provider_cache, v, out_dim=None)
            df = -df_neg  # df/dθ · v
            return self.transform.jvp(transform_cache, df, out_dim)

        # Segmented providers may pass per-output local vectors when out_dim is set.
        # Build a full df tensor with zeros on unaffected channels.
        df_neg_k = self.provider.jvp(provider_cache, v, out_dim=out_dim)
        df_k = -df_neg_k

        f = provider_cache.get("f", cache.get("f", None))
        if torch.is_tensor(f) and f.ndim >= 2:
            O_in = int(f.shape[-1])
        else:
            O_in = int(self._provider_n_outputs or (int(out_dim) + 1))

        if df_k.ndim == 1 or (df_k.ndim == 2 and df_k.shape[-1] == 1):
            vec = df_k.reshape(df_k.shape[0], -1)[:, 0]
            df_full = vec.new_zeros(vec.shape[0], O_in)
            if int(out_dim) < O_in:
                df_full[:, int(out_dim)] = vec
                return self.transform.jvp(transform_cache, df_full, out_dim)
        return self.transform.jvp(transform_cache, df_k, out_dim)

    def vjp(self, cache, w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute VJP through the composed transform.

        For r = g(y, f(x;θ)), the VJP is:
            (dr/dθ)^T · w = (df/dθ)^T · (∂g/∂f)^T · w

        The provider's vjp (in residual convention) computes -J_f^T · v.
        We need J_f^T · u where u = (∂g/∂f)^T · w.
        So we pass u to get -J_f^T · u, then negate to get J_f^T · u.
        """
        provider_cache = cache["provider"]
        transform_cache = cache["transform"]
        output_dim_changed = bool(cache.get("_output_dim_changed", False))

        # First apply transform's VJP: u = (∂g/∂f)^T · w
        # This gives gradient w.r.t. f, shape (B, O_in)
        u = self.transform.vjp(transform_cache, w, out_dim)

        if out_dim is None or output_dim_changed:
            # Provider VJP computes -J_f^T · u (residual convention)
            # Returns shape (O_in, P_per_output) in OSTP order
            provider_vjp = self.provider.vjp(provider_cache, u, out_dim=None)
            result = -provider_vjp.flatten()
            return result

        # Segmented local out_dim path: provider expects a single channel cotangent.
        if torch.is_tensor(u) and u.ndim >= 2:
            if u.shape[-1] > int(out_dim):
                u_local = u[..., int(out_dim)]
            else:
                u_local = u[..., 0]
        else:
            u_local = u
        provider_vjp = self.provider.vjp(provider_cache, u_local, out_dim=out_dim)
        return -provider_vjp.flatten()

    # ---- Dense/Diag (explicit Jacobian construction) ----
    def jacobian(self, cache, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute the explicit Jacobian of the transformed residuals.

        This uses the provider's explicit Jacobian in residual convention
        (i.e. provider returns -J_f) and applies the residual transform's
        Jacobian via a *vectorized* chain rule.

        Implementation detail
        ---------------------
        Most ResidualTransform implementations are naturally written in
        (..., O_in) semantics (output dimension is the last axis). To avoid
        a slow per-column loop over parameters, we transpose the provider
        Jacobian so that O_in is last:

            J_f  : (B, O_in, P)  ->  df : (B, P, O_in)
            J_rᵀ : (B, P, O_out) ->  J_r: (B, O_out, P)

        where J_r = (∂r/∂f) @ J_f.
        """
        provider_cache = cache["provider"]
        transform_cache = cache["transform"]

        if not hasattr(self.provider, "jacobian"):
            raise NotImplementedError("Provider does not support explicit Jacobian")

        # Provider Jacobian is residual-oriented: J_provider = ∂(y-f)/∂p = -J_f
        J_f_neg = self.provider.jacobian(provider_cache, out_dim=None)  # (B, O_in, P)
        J_f = -J_f_neg                                                  # (B, O_in, P)

        # Put model-output dimension last so transforms can act in one call
        df = J_f.transpose(1, 2)                                        # (B, P, O_in)

        if out_dim is None:
            J_r_T = self.transform.jvp(transform_cache, df, None)        # (B, P, O_out)
            return J_r_T.transpose(1, 2).contiguous()                    # (B, O_out, P)

        j = self.transform.jvp(transform_cache, df, out_dim)             # (B, P)
        return j.unsqueeze(1).contiguous()                               # (B, 1, P)

    def dense(self, cache, out_dim: Optional[int] = None) -> Tensor:
        """Compute J^T J for the transformed residuals."""
        J = self.jacobian(cache, out_dim)
        if out_dim is None:
            B, O, P = J.shape
            J_flat = J.view(B * O, P)
        else:
            J_flat = J.squeeze(1)  # (B, P)
        return J_flat.T @ J_flat

    def diag(self, cache, out_dim: Optional[int] = None) -> Tensor:
        """Compute diag(J^T J) for the transformed residuals."""
        J = self.jacobian(cache, out_dim)
        if out_dim is None:
            return (J * J).sum(dim=(0, 1))
        else:
            return (J.squeeze(1) ** 2).sum(dim=0)

    # ---- Block iteration ----
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        # Call positionally for compatibility with providers that use
        # either `block_size` or `block_size_target` as the parameter name.
        for blk in self.provider.blocks(block_size, shuffle=shuffle):
            # If transformed residual channels differ from provider outputs,
            # force a coupled solve by marking all dimensions as non-separable.
            output_dim_changed = (
                self._provider_n_outputs is not None
                and int(self.transform.n_outputs) != int(self._provider_n_outputs)
            )
            if self.preserve_owner:
                if output_dim_changed and isinstance(blk, dict) and torch.is_tensor(blk.get("dimension_map", None)):
                    b = dict(blk)
                    b["dimension_map"] = torch.full_like(b["dimension_map"], -1)
                    yield b
                else:
                    yield blk
            else:
                b = dict(blk)
                b["owner"] = id(self)
                if output_dim_changed and torch.is_tensor(b.get("dimension_map", None)):
                    b["dimension_map"] = torch.full_like(b["dimension_map"], -1)
                yield b

    def pre_block(self, p_vec: Tensor, **kw):
        self.provider.pre_block(p_vec, **kw)

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)
