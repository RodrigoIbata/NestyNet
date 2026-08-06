# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Mapping

import torch

from nestynet.adaptors._protocols import LAProvider

Tensor = torch.Tensor
BatchKeyMode = Literal["single", "data_ptr", "fingerprint"]
AuxMode = Literal["moreau", "admm"]
ObservableKind = Literal["prediction", "residual"]
WeightSpec = float | Tensor | str | None


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex128:
        return torch.float64
    return dtype


def _as_weight_like(weight: float | Tensor | None, ref: Tensor) -> Tensor:
    rdtype = _real_dtype(ref.dtype)
    if weight is None:
        out = torch.ones((), dtype=rdtype, device=ref.device)
    else:
        out = torch.as_tensor(weight, dtype=rdtype, device=ref.device)
    if bool((out <= 0).any().item()):
        raise ValueError("auxiliary metric weights must be strictly positive")
    return out


def _weighted_sqnorm(x: Tensor, weight: float | Tensor | None) -> Tensor:
    w = _as_weight_like(weight, x)
    val = x.abs().square() if x.is_complex() else x.square()
    return (w * val).sum()


def _broadcast_param(x: float | Tensor | None, ref: Tensor) -> Tensor | None:
    if x is None:
        return None
    return torch.as_tensor(x, dtype=_real_dtype(ref.dtype), device=ref.device)


def _require_real(name: str, x: Tensor) -> None:
    if x.is_complex():
        raise ValueError(f"{name} does not support complex-valued auxiliary observables")


def soft_threshold(v: Tensor, threshold: float | Tensor) -> Tensor:
    """Elementwise soft-thresholding."""
    t = torch.as_tensor(threshold, dtype=_real_dtype(v.dtype), device=v.device)
    return torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)


class ProxOperator:
    """Base class for separable proximal operators used by :class:`ProxAuxProvider`."""

    kind = "base"

    def prox(self, v: Tensor, rho: float, weight: float | Tensor | None = None) -> Tensor:
        raise NotImplementedError

    def original_value(self, y: Tensor) -> Tensor:
        raise NotImplementedError

    def diagnostics(self, y: Tensor) -> dict[str, float | int | str]:
        return {"type": self.kind}


@dataclass(slots=True)
class BoxProx(ProxOperator):
    """Projection onto lower/upper box bounds.

    ``lower=None`` leaves the lower side unconstrained. ``upper=None`` leaves
    the upper side unconstrained.
    """

    lower: float | Tensor | None = None
    upper: float | Tensor | None = None
    kind: str = "box"

    def __post_init__(self) -> None:
        if self.lower is None and self.upper is None:
            raise ValueError("BoxProx requires at least one finite bound")

    def prox(self, v: Tensor, rho: float, weight: float | Tensor | None = None) -> Tensor:
        if not math.isfinite(float(rho)) or float(rho) <= 0.0:
            raise ValueError("rho must be strictly positive")
        _require_real("BoxProx", v)
        z = v
        lower = _broadcast_param(self.lower, v)
        upper = _broadcast_param(self.upper, v)
        if lower is not None:
            z = torch.maximum(z, lower)
        if upper is not None:
            z = torch.minimum(z, upper)
        return z

    def original_value(self, y: Tensor) -> Tensor:
        _require_real("BoxProx", y)
        violated = torch.zeros((), dtype=torch.bool, device=y.device)
        lower = _broadcast_param(self.lower, y)
        upper = _broadcast_param(self.upper, y)
        if lower is not None:
            violated = violated | bool((y < lower).any().item())
        if upper is not None:
            violated = violated | bool((y > upper).any().item())
        value = float("inf") if bool(violated.item()) else 0.0
        return torch.as_tensor(value, dtype=_real_dtype(y.dtype), device=y.device)

    def diagnostics(self, y: Tensor) -> dict[str, float | int | str]:
        _require_real("BoxProx", y)
        lower = _broadcast_param(self.lower, y)
        upper = _broadcast_param(self.upper, y)
        lower_violation = torch.zeros_like(y)
        upper_violation = torch.zeros_like(y)
        violated = torch.zeros_like(y, dtype=torch.bool)
        if lower is not None:
            lower_violation = torch.clamp(lower - y, min=0.0)
            violated = violated | (y < lower)
        if upper is not None:
            upper_violation = torch.clamp(y - upper, min=0.0)
            violated = violated | (y > upper)
        violation = torch.maximum(lower_violation, upper_violation)
        return {
            "type": self.kind,
            "max_lower_violation": float(lower_violation.max().item()) if lower_violation.numel() else 0.0,
            "max_upper_violation": float(upper_violation.max().item()) if upper_violation.numel() else 0.0,
            "max_violation": float(violation.max().item()) if violation.numel() else 0.0,
            "mean_violation": float(violation.mean().item()) if violation.numel() else 0.0,
            "n_violated": int(violated.sum().item()),
        }


@dataclass(slots=True)
class L1Prox(ProxOperator):
    """Weighted soft-thresholding prox for ``lambda_value * ||z||_1``."""

    lambda_value: float
    kind: str = "l1"

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.lambda_value)) or float(self.lambda_value) < 0.0:
            raise ValueError("lambda_value must be finite and non-negative")

    def prox(self, v: Tensor, rho: float, weight: float | Tensor | None = None) -> Tensor:
        if not math.isfinite(float(rho)) or float(rho) <= 0.0:
            raise ValueError("rho must be strictly positive")
        _require_real("L1Prox", v)
        w = _as_weight_like(weight, v)
        threshold = float(self.lambda_value) / (float(rho) * w)
        return soft_threshold(v, threshold)

    def original_value(self, y: Tensor) -> Tensor:
        _require_real("L1Prox", y)
        return torch.as_tensor(float(self.lambda_value), dtype=_real_dtype(y.dtype), device=y.device) * y.abs().sum()

    def diagnostics(self, y: Tensor) -> dict[str, float | int | str]:
        _require_real("L1Prox", y)
        return {
            "type": self.kind,
            "l1_value": float((float(self.lambda_value) * y.abs().sum()).item()),
            "n_nonzero": int((y != 0).sum().item()),
        }


def PositivityProx() -> BoxProx:
    return BoxProx(lower=0.0, upper=None, kind="positive")


def NonPositivityProx() -> BoxProx:
    return BoxProx(lower=None, upper=0.0, kind="nonpositive")


@dataclass
class _AuxState:
    z: Tensor
    u: Tensor
    z_old: Tensor
    last_y: Tensor


class ProxAuxProvider(torch.nn.Module, LAProvider):
    """Observable-space proximal auxiliary residual provider.

    The wrapped provider supplies the observable derivative machinery.  This
    provider changes only the LM-visible residual to

        sqrt(rho) * sqrt(W) * (h(theta) - Z + u)

    and updates ``Z``/``u`` only from accepted optimizer steps.
    """

    is_prox_aux_block = True

    def __init__(
        self,
        provider: LAProvider,
        prox: ProxOperator,
        *,
        name: str = "prox_aux",
        observable: ObservableKind | Callable[[LAProvider, Mapping[str, Any], Any], Tensor] = "prediction",
        mode: AuxMode = "moreau",
        rho_start: float = 1.0,
        rho_final: float | None = None,
        ramp: str = "cosine",
        ramp_start_accepted: int = 0,
        ramp_length_accepted: int = 1,
        weight: WeightSpec = None,
        batch_key: BatchKeyMode | Callable[[Any, Mapping[str, Any]], Any] = "single",
        enabled: bool = True,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.provider = provider
        self.prox_operator = prox
        self.name = str(name)
        self.observable = observable
        self.mode = str(mode or "moreau").lower()
        if self.mode not in {"moreau", "admm"}:
            raise ValueError("mode must be 'moreau' or 'admm'")
        if not math.isfinite(float(rho_start)) or float(rho_start) <= 0.0:
            raise ValueError("rho_start must be strictly positive")
        self.rho_start = float(rho_start)
        self.rho_final = float(rho_start if rho_final is None else rho_final)
        if not math.isfinite(self.rho_final) or self.rho_final <= 0.0:
            raise ValueError("rho_final must be strictly positive")
        self.rho = float(self.rho_start)
        self.ramp = str(ramp or "cosine").lower()
        self.ramp_start_accepted = int(ramp_start_accepted)
        self.ramp_length_accepted = max(1, int(ramp_length_accepted))
        self.weight = weight
        self.batch_key = batch_key
        self.enabled = bool(enabled)
        self.rho_frozen = False
        self.diagnostics_last: dict[str, Any] = {"name": self.name, "enabled": self.enabled}
        self._states: dict[Any, _AuxState] = {}

    @property
    def base_model(self):
        return getattr(self.provider, "base_model", getattr(self.provider, "model", None))

    def base_models(self):
        if hasattr(self.provider, "base_models"):
            return self.provider.base_models()
        bm = self.base_model
        return [] if bm is None else [bm]

    @property
    def n_params(self) -> int:
        return self.num_parameters()

    @property
    def n_outputs(self) -> int:
        if hasattr(self.provider, "n_outputs"):
            val = getattr(self.provider, "n_outputs")
            if val is not None:
                return int(val)
        fn = getattr(self.provider, "num_outputs", None)
        if callable(fn):
            return int(fn())
        return 1

    def num_parameters(self) -> int:
        if hasattr(self.provider, "num_parameters"):
            return int(self.provider.num_parameters())
        return int(getattr(self.provider, "n_params"))

    def named_parameters(self, *args, **kwargs):
        if hasattr(self.provider, "named_parameters"):
            yield from self.provider.named_parameters(*args, **kwargs)

    def named_buffers(self, *args, **kwargs):
        if hasattr(self.provider, "named_buffers"):
            yield from self.provider.named_buffers(*args, **kwargs)

    def parameters(self, *args, **kwargs):
        if hasattr(self.provider, "parameters"):
            yield from self.provider.parameters(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return self.provider(*args, **kwargs)

    def pre_block(self, block=None, *, theta: Tensor | None = None, **kwargs) -> None:
        fn = getattr(self.provider, "pre_block", None)
        if fn is None:
            return
        try:
            fn(block=block, theta=theta)
        except TypeError:
            try:
                fn(block=block)
            except TypeError:
                fn(**kwargs)

    def pre_block_hook(self, *args, **kwargs) -> None:
        fn = getattr(self.provider, "pre_block_hook", None)
        if fn is not None:
            fn(*args, **kwargs)

    def blocks(self, *args, **kwargs) -> Iterable[Mapping[str, Any]]:
        for blk in self.provider.blocks(*args, **kwargs):
            if isinstance(blk, Mapping):
                out = dict(blk)
                out["owner"] = id(self)
                out.setdefault("name", self.name)
                yield out
            else:
                blk.owner = id(self)
                if getattr(blk, "name", None) is None:
                    blk.name = self.name
                yield blk

    def _state_key(self, data: Any, inner_cache: Mapping[str, Any]) -> Any:
        key_mode = self.batch_key
        if callable(key_mode):
            return key_mode(data, inner_cache)
        if key_mode == "single":
            return "__single__"
        x = inner_cache.get("x", None)
        if x is None:
            return "__analytic__"
        if key_mode == "data_ptr":
            return (tuple(x.shape), str(x.device), str(x.dtype), int(x.untyped_storage().data_ptr()))
        if key_mode == "fingerprint":
            xd = x.detach()
            flat = xd.reshape(-1)
            if flat.numel() == 0:
                return (tuple(x.shape), str(x.device), str(x.dtype), 0)
            vals = flat.real if flat.is_complex() else flat
            stats = torch.stack(
                [
                    vals[0].to(torch.float64),
                    vals[-1].to(torch.float64),
                    vals.mean().to(torch.float64),
                    vals.sum().to(torch.float64),
                ]
            )
            return (tuple(x.shape), str(x.device), str(x.dtype), tuple(float(v) for v in stats.cpu()))
        raise ValueError(f"unknown batch_key mode {key_mode!r}")

    def _observe(self, inner_cache: Mapping[str, Any], data: Any, *, track_grad: bool = False) -> Tensor:
        obs = self.observable
        if callable(obs):
            return obs(self.provider, inner_cache, data)
        kind = str(obs or "prediction").lower()
        if kind == "prediction":
            f = inner_cache.get("f", None)
            if f is not None:
                return f
            y = inner_cache.get("y", None)
            if y is not None:
                r = self.provider.residuals(inner_cache, data, track_grad=track_grad)
                return y - r
            raise RuntimeError(
                "prediction observable requires cache['f'] or cache['y'] plus provider residuals"
            )
        if kind == "residual":
            return self.provider.residuals(inner_cache, data, track_grad=track_grad)
        raise ValueError(f"unknown auxiliary observable {obs!r}")

    def _observable_sign(self) -> float:
        obs = self.observable
        if callable(obs):
            raise RuntimeError("callable observables must subclass ProxAuxProvider to define jvp/vjp")
        return -1.0 if str(obs or "prediction").lower() == "prediction" else 1.0

    def build_cache(self, data, **kw):
        if kw.get("segments", None) is None:
            active_segments = getattr(self.provider, "_active_segments", None)
            if callable(active_segments):
                kw = dict(kw)
                kw["segments"] = active_segments()
        inner = self.provider.build_cache(data, **kw)
        aux_weight = None
        if isinstance(data, (tuple, list)) and len(data) >= 3:
            aux_weight = data[2]
        if aux_weight is None:
            aux_weight = inner.get("y_sigma", None)
        y = self._observe(inner, data, track_grad=False)
        out = dict(inner)
        out.update(
            {
                "inner": inner,
                "adaptor": self,
                "aux_y": y,
                "aux_weight": aux_weight,
                "aux_state_key": self._state_key(data, inner),
                "aux_provider": self,
                "SegmentedModel": inner.get("SegmentedModel", False),
                "S": inner.get("S", 1),
                "Pseg": inner.get("Pseg", self.num_parameters()),
                "O": inner.get("O", y.shape[-1] if y.ndim > 0 else 1),
            }
        )
        return out

    def _state_for(self, key: Any, y: Tensor, weight: WeightSpec = None) -> _AuxState:
        state = self._states.get(key)
        if state is not None:
            if tuple(state.z.shape) != tuple(y.shape):
                raise RuntimeError(
                    f"aux block {self.name!r} saw shape {tuple(y.shape)} for key {key!r}, "
                    f"but existing Z has shape {tuple(state.z.shape)}"
                )
            return state
        u = torch.zeros_like(y.detach())
        z = self.prox_operator.prox(y.detach() + u, self.rho, weight).detach()
        state = _AuxState(z=z, u=u, z_old=z.clone(), last_y=y.detach().clone())
        self._states[key] = state
        return state

    def _weight_for(self, y: Tensor, cache: Mapping[str, Any] | None = None) -> Tensor:
        weight = self.weight
        if isinstance(weight, str):
            key = weight.strip().lower()
            if key not in {"y_sigma", "aux_weight"}:
                raise ValueError(
                    "string auxiliary weights must be 'y_sigma' or 'aux_weight'"
                )
            if cache is None:
                raise RuntimeError(
                    f"auxiliary weight={weight!r} requires a cache with batch-local weights"
                )
            w = cache.get(key, None)
            if w is None and key == "aux_weight":
                w = cache.get("y_sigma", None)
            if w is None and key == "y_sigma":
                w = cache.get("aux_weight", None)
            if w is None:
                raise RuntimeError(
                    f"auxiliary weight={weight!r} requires cache[{key!r}]"
                )
            return _as_weight_like(w, y)
        return _as_weight_like(weight, y)

    def _scale_for(
        self,
        y: Tensor,
        out_dim: int | None = None,
        *,
        cache: Mapping[str, Any] | None = None,
    ) -> Tensor:
        w = self._weight_for(y, cache)
        scale = math.sqrt(float(self.rho)) * torch.sqrt(w)
        if out_dim is not None and scale.ndim > 0 and scale.shape[-1] > 1:
            scale = scale[..., out_dim]
        return scale

    def residuals(self, cache, data=None, track_grad: bool = False) -> Tensor:
        y = cache["aux_y"]
        if not self.enabled:
            r = torch.zeros_like(y)
            return r if track_grad else r.detach()
        weight = self._weight_for(y, cache)
        state = self._state_for(cache["aux_state_key"], y, weight=weight)
        z = state.z.to(device=y.device, dtype=y.dtype)
        u = state.u.to(device=y.device, dtype=y.dtype)
        r = self._scale_for(y, cache=cache) * (y - z + u)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad: bool = False):
        if callable(self.observable) or str(self.observable or "prediction").lower() != "prediction":
            raise RuntimeError("residuals_lm fallback is only implemented for prediction observables")
        if isinstance(data, (tuple, list)):
            x = data[0]
        else:
            raise TypeError("data must be a tuple/list")
        y_obs = model_fn(x)
        key = "__single__" if self.batch_key == "single" else ("lm_fallback", tuple(y_obs.shape))
        state = self._state_for(key, y_obs)
        r = self._scale_for(y_obs) * (y_obs - state.z.to(y_obs) + state.u.to(y_obs))
        return r if track_grad else r.detach()

    def jvp(self, cache, v, out_dim=None, **kw):
        sign = self._observable_sign()
        inner = cache["inner"]
        jv = self.provider.jvp(inner, v, out_dim=out_dim, **kw)
        if not self.enabled:
            return torch.zeros_like(jv)
        y = cache["aux_y"]
        scale = self._scale_for(y, out_dim=out_dim, cache=cache)
        if scale.ndim > 0 and scale.shape != jv.shape and scale.numel() == jv.numel():
            scale = scale.reshape_as(jv)
        return sign * scale * jv

    def vjp(self, cache, w, out_dim=None, **kw):
        sign = self._observable_sign()
        inner = cache["inner"]
        y = cache["aux_y"]
        scale = self._scale_for(y, out_dim=out_dim, cache=cache)
        if scale.ndim > 0 and scale.shape != w.shape and scale.numel() == w.numel():
            scale = scale.reshape_as(w)
        out = self.provider.vjp(inner, scale * w, out_dim=out_dim, **kw)
        return torch.zeros_like(out) if not self.enabled else sign * out

    def jacobian(self, cache, out_dim=None):
        sign = self._observable_sign()
        fn = getattr(self.provider, "jacobian", None)
        if fn is None:
            raise AttributeError("wrapped provider does not expose jacobian")
        J = fn(cache["inner"], out_dim=out_dim)
        if not self.enabled:
            return torch.zeros_like(J)
        scale = self._scale_for(cache["aux_y"], out_dim=out_dim, cache=cache)
        while scale.ndim < J.ndim - 1:
            scale = scale.unsqueeze(-1)
        return sign * scale.unsqueeze(-1) * J

    def dense(self, cache, out_dim=None):
        if not self.enabled:
            P = int(cache.get("S", 1)) * int(cache.get("Pseg", self.num_parameters()))
            y = cache["aux_y"]
            return y.new_zeros((P, P))
        try:
            J = self.jacobian(cache, out_dim=out_dim)
            J2 = J.reshape(-1, J.shape[-1])
            return J2.mH @ J2 if J2.is_complex() else J2.T @ J2
        except AttributeError:
            y = cache["aux_y"]
            P = int(self.num_parameters())
            cols = []
            eye = torch.eye(P, dtype=y.dtype, device=y.device)
            for j in range(P):
                cols.append(self.jvp(cache, eye[j], out_dim=out_dim).reshape(-1))
            J2 = torch.stack(cols, dim=1) if cols else y.new_zeros((y.numel(), 0))
            return J2.mH @ J2 if J2.is_complex() else J2.T @ J2

    def diag(self, cache, out_dim=None):
        H = self.dense(cache, out_dim=out_dim)
        d = H.diagonal()
        return d.real if d.is_complex() else d

    def dense_jacobian(self, theta=None, cache=None):
        if cache is None:
            cache = theta
        return self.jacobian(cache)

    def dense_hessian(self, theta=None, cache=None):
        if cache is None:
            cache = theta
        return self.dense(cache)

    def augmented_value_from_cache(self, cache) -> Tensor:
        y = cache["aux_y"].detach()
        weight = self._weight_for(y, cache)
        state = self._state_for(cache["aux_state_key"], y, weight=weight)
        z = state.z.to(device=y.device, dtype=y.dtype)
        u = state.u.to(device=y.device, dtype=y.dtype)
        return 0.5 * float(self.rho) * _weighted_sqnorm(y - z + u, weight)

    def original_value_from_cache(self, cache) -> Tensor:
        return self.prox_operator.original_value(cache["aux_y"].detach())

    def profiled_value_from_cache(self, cache) -> Tensor:
        y = cache["aux_y"].detach()
        weight = self._weight_for(y, cache)
        state = self._state_for(cache["aux_state_key"], y, weight=weight)
        v = y + state.u.to(device=y.device, dtype=y.dtype)
        z = self.prox_operator.prox(v, self.rho, weight)
        return self.prox_operator.original_value(z) + 0.5 * float(self.rho) * _weighted_sqnorm(z - v, weight)

    def diagnostics_from_cache(self, cache) -> dict[str, Any]:
        y = cache["aux_y"].detach()
        weight = self._weight_for(y, cache)
        state = self._state_for(cache["aux_state_key"], y, weight=weight)
        z = state.z.to(device=y.device, dtype=y.dtype)
        u = state.u.to(device=y.device, dtype=y.dtype)
        diff = y - z
        primal = math.sqrt(float(_weighted_sqnorm(diff, weight).item()))
        dual = math.sqrt(float(_weighted_sqnorm(z - state.z_old.to(z), weight).item())) * float(self.rho)
        r_aux = self._scale_for(y, cache=cache) * (diff + u)
        diag = {
            "name": self.name,
            "enabled": self.enabled,
            "rho": float(self.rho),
            "mode": self.mode,
            "augmented_value": float(self.augmented_value_from_cache(cache).item()),
            "profiled_value": float(self.profiled_value_from_cache(cache).item()),
            "primal_residual_norm": primal,
            "dual_residual_norm": dual,
            "aux_residual_norm": float(torch.linalg.norm(r_aux.reshape(-1)).item()) if r_aux.numel() else 0.0,
        }
        original = self.original_value_from_cache(cache)
        diag["original_value"] = float(original.item()) if bool(torch.isfinite(original).item()) else float("inf")
        diag.update(self.prox_operator.diagnostics(y))
        return diag

    def update_aux_from_cache(self, cache) -> dict[str, Any]:
        y = cache["aux_y"].detach()
        key = cache["aux_state_key"]
        weight = self._weight_for(y, cache)
        state = self._state_for(key, y, weight=weight)
        state.z_old = state.z.detach().clone()
        u = state.u.to(device=y.device, dtype=y.dtype)
        z_new = self.prox_operator.prox(y + u, self.rho, weight).detach()
        if self.mode == "admm":
            u_new = (u + y - z_new).detach()
        else:
            u_new = torch.zeros_like(z_new)
        state.z = z_new
        state.u = u_new
        state.last_y = y.detach().clone()
        self.diagnostics_last = self.diagnostics_from_cache(cache)
        return dict(self.diagnostics_last)

    def update_rho(self, accepted_count: int, diagnostics: Mapping[str, Any] | None = None) -> float:
        if self.rho_frozen or self.ramp in {"none", "constant"}:
            return float(self.rho)
        if self.ramp != "cosine":
            raise ValueError(f"unknown rho ramp {self.ramp!r}")
        s = (int(accepted_count) - int(self.ramp_start_accepted)) / float(self.ramp_length_accepted)
        s = min(max(s, 0.0), 1.0)
        ramp = 0.5 * (1.0 - math.cos(math.pi * s))
        self.rho = float(self.rho_start + (self.rho_final - self.rho_start) * ramp)
        return float(self.rho)

    def note_lm_result(self, *, accepted: bool, damping: float | None = None) -> None:
        self.diagnostics_last = {
            **self.diagnostics_last,
            "lm_accepted": bool(accepted),
            "lm_damping": None if damping is None else float(damping),
        }

    def update_from_module(
        self,
        residual_module,
        *,
        device: torch.device,
        accepted_count: int,
        damping: float | None = None,
        max_batches: int | None = None,
    ) -> list[dict[str, Any]]:
        self.note_lm_result(accepted=True, damping=damping)
        caches = []
        for data in residual_module.batch_iter(device, max_batches=max_batches):
            cache = self.build_cache(data)
            caches.append(cache)
            self.update_aux_from_cache(cache)
        self.update_rho(accepted_count, self.diagnostics_last)
        # Diagnostics should report the rho that will be used by the next
        # frozen LM linearization, not the pre-ramp value from the just-finished
        # accepted step.
        diags = [self.diagnostics_from_cache(cache) for cache in caches]
        if diags:
            self.diagnostics_last = dict(diags[-1])
        return diags


def make_prox_aux_module(
    block: ProxAuxProvider,
    dataloader=None,
    *,
    device: torch.device | None = None,
    module_weight: float = 1.0,
    normalization: str = "sum",
    can_cache: bool = False,
    cache_all_batches: bool = False,
):
    """Build a ``ResidualsModule`` for a proximal auxiliary block."""
    from nestynet.optimizer.gauss_newton_ops import ResidualsModule

    if device is None:
        try:
            device = next(block.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    rm = ResidualsModule(
        providers=[block],
        dataloader=dataloader,
        device=device,
        weight=float(module_weight),
        normalization=normalization,
        can_cache=can_cache,
        cache_all_batches=cache_all_batches,
    )
    rm.adaptive_role = "constraint"
    rm.prox_aux_name = block.name
    return rm


def positive_prediction_block(provider: LAProvider, **kwargs) -> ProxAuxProvider:
    return ProxAuxProvider(provider, PositivityProx(), observable="prediction", **kwargs)


def nonpositive_prediction_block(provider: LAProvider, **kwargs) -> ProxAuxProvider:
    return ProxAuxProvider(provider, NonPositivityProx(), observable="prediction", **kwargs)


def box_prediction_block(
    provider: LAProvider,
    *,
    lower: float | Tensor | None = None,
    upper: float | Tensor | None = None,
    **kwargs,
) -> ProxAuxProvider:
    return ProxAuxProvider(provider, BoxProx(lower=lower, upper=upper), observable="prediction", **kwargs)


def l1_observable_block(
    provider: LAProvider,
    *,
    lambda_value: float,
    observable: ObservableKind = "prediction",
    **kwargs,
) -> ProxAuxProvider:
    return ProxAuxProvider(provider, L1Prox(lambda_value=lambda_value), observable=observable, **kwargs)


__all__ = [
    "ProxOperator",
    "BoxProx",
    "L1Prox",
    "PositivityProx",
    "NonPositivityProx",
    "ProxAuxProvider",
    "make_prox_aux_module",
    "soft_threshold",
    "positive_prediction_block",
    "nonpositive_prediction_block",
    "box_prediction_block",
    "l1_observable_block",
]
