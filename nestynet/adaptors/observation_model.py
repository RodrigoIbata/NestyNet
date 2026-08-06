# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Observation-model provider: likelihood ∘ response-operator ∘ latent model.

Forward chain (theta are the latent-model parameters)::

    theta -> f(X_lat; theta) -> mu = A f -> r = rho(y, mu)
             latent provider    response    likelihood family

with objective ``Phi = 0.5 * ||r||**2``.  The response operator ``A``
(:mod:`~nestynet.adaptors.response_operators`) carries the observation
geometry -- binning, masks/selection, PSF convolution, projection -- and the
likelihood family (:mod:`~nestynet.adaptors.likelihoods`) carries the
statistics as deviance residuals, so ``Phi`` is the true (half) deviance and
every predictive-LM safeguard remains statistically exact.

Composition conventions:

* Links go *inside* the operator: for positive intensities compose
  ``ObservationModelProvider(OutputLinkAdaptor(seg, ExpLink()), ...)`` so that
  ``mu = A exp(u)`` -- completeness and response act on intensity, never on
  the log.
* Correlated Gaussian noise is a ``GaussianFamily(whitener=L)`` argument, not
  a layer.

Design (fixed design): the provider owns the latent nodes ``x_latent``, the
operator, and the observed vector ``y``; it is a full-batch provider
(``uses_dataloader = False``) and the operator is built once and held fixed.
The wrapped latent provider is driven through the standard residual interface
with a zero-target batch at the latent nodes, so its residual is exactly
``-f`` and its jvp/vjp are exactly the model-Jacobian products in residual
semantics; any provider honouring that interface (SegmentedAdaptor,
OutputLinkAdaptor, stacked adaptors, ...) works unchanged.

Optimizer-facing structure is deliberately conservative in this first
version: the cache declares ``SegmentedModel=False`` with a single full
parameter block, ``dimension_map`` is collapsed to ``-1`` and the blocks'
``linear_mask`` is zeroed (the wrapped model's amplitude refinement would
otherwise be solved against the zero-target latent batch).  Segment-native
SPLA fast paths and the child's ``linear_refinement`` hook are explicitly
blocked from attribute fallback for the same reason; matrix-free solves and
the Nystroem preconditioner work unchanged through jvp/vjp.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from nestynet.adaptors._protocols import ExactCurvatureProvider, LAProvider
from nestynet.adaptors.likelihoods import LikelihoodFamily
from nestynet.adaptors.response_operators import ResponseOperator


class ObservationModelProvider(torch.nn.Module, LAProvider):
    """LM provider for observed data ``y ~ family(A f(x_latent; theta))``."""

    #: child attributes that must not be discoverable through fallback:
    #: the optimizer probes capabilities with ``hasattr`` and would otherwise
    #: run the child's hook against this provider's cache or, worse, refine
    #: amplitudes against the zero-target latent batch.
    _BLOCKED_CHILD_ATTRS = frozenset({"linear_refinement"})

    def __init__(
        self,
        provider: torch.nn.Module,
        *,
        operator: ResponseOperator,
        family: LikelihoodFamily,
        y: torch.Tensor,
        x_latent: torch.Tensor,
    ) -> None:
        torch.nn.Module.__init__(self)
        for need in ("build_cache", "residuals", "jvp", "vjp"):
            if not callable(getattr(provider, need, None)):
                raise TypeError(f"ObservationModelProvider expects a provider with a {need} method")
        self.provider = provider
        self.operator = operator
        self.family = family

        x_lat = torch.as_tensor(x_latent)
        if x_lat.ndim == 1:
            x_lat = x_lat.unsqueeze(-1)
        if x_lat.ndim != 2:
            raise ValueError("x_latent must have shape (Q, Nx)")
        if int(operator.num_cols) != int(x_lat.shape[0]):
            raise ValueError(
                f"operator.num_cols ({int(operator.num_cols)}) must equal the number of "
                f"latent nodes ({int(x_lat.shape[0])})"
            )

        y_t = torch.as_tensor(y, dtype=x_lat.dtype)
        if y_t.ndim == 1:
            y_t = y_t.unsqueeze(-1)
        if y_t.ndim != 2:
            raise ValueError("y must have shape (M,) or (M, O)")
        if int(y_t.shape[0]) != int(operator.num_rows):
            raise ValueError(
                f"y has {int(y_t.shape[0])} rows but the operator produces {int(operator.num_rows)}"
            )

        self.register_buffer("x_latent", x_lat.contiguous())
        self.register_buffer("y_obs", y_t.contiguous())
        self.register_buffer(
            "_y0", torch.zeros(int(x_lat.shape[0]), int(y_t.shape[1]), dtype=x_lat.dtype)
        )
        self._O = int(y_t.shape[1])
        self._n_res_rows = int(family.n_rows(int(operator.num_rows)))

        self.uses_dataloader = False
        self.disable_robust_loss = True
        self.disable_robust_scale = True

    # ------------------------------------------------------------------
    # attribute fallback (with capability blocklist)
    # ------------------------------------------------------------------
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name.startswith("spla_") or name in type(self)._BLOCKED_CHILD_ATTRS:
                raise
            return getattr(super().__getattr__("provider"), name)

    # ------------------------------------------------------------------
    # parameter facade
    # ------------------------------------------------------------------
    def num_parameters(self) -> int:
        return int(self.provider.num_parameters())

    @property
    def n_params(self) -> int:
        return self.num_parameters()

    @property
    def n_outputs(self) -> int:
        return self._O

    def base_models(self):
        if hasattr(self.provider, "base_models"):
            return self.provider.base_models()
        bm = getattr(self.provider, "base_model", None)
        return [] if bm is None else [bm]

    def _provider_ostp_to_tsop(self, v: torch.Tensor) -> torch.Tensor:
        """OSTP -> storage mapping, resolved from the deepest wrapped provider.

        Wrapper adaptors (e.g. OutputLinkAdaptor) do not reorder parameters,
        so the leaf provider's mapping is the chain's mapping; walking the
        ``provider`` chain finds it even when intermediate wrappers do not
        forward the attribute.
        """
        node = self.provider
        while node is not None:
            mapper = getattr(node, "_provider_ostp_to_tsop", None)
            if callable(mapper):
                return mapper(v)
            node = getattr(node, "provider", None)
        return v

    # ------------------------------------------------------------------
    # forward chain
    # ------------------------------------------------------------------
    def _latent_values(self, provider_cache: Dict[str, Any], *, track_grad: bool = False) -> torch.Tensor:
        """Latent model values f at the latent nodes, shape (Q, O)."""
        r_child = self.provider.residuals(
            provider_cache, (self.x_latent, self._y0), track_grad=track_grad
        )
        f = -r_child  # zero targets: r_child = 0 - f
        if f.ndim == 1:
            f = f.unsqueeze(-1)
        if int(f.shape[-1]) != self._O:
            raise ValueError(
                f"latent provider produced {int(f.shape[-1])} outputs, but y has {self._O}"
            )
        return f

    def predicted(self, cache: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """Predicted observables mu = A f at the current parameters."""
        if cache is None:
            cache = self.build_cache(None)
        return cache["mu"]

    def forward(self) -> torch.Tensor:
        provider_cache = self.provider.build_cache((self.x_latent, self._y0, None))
        f = self._latent_values(provider_cache)
        return self.family.mu_guard(self.operator.matvec(f))

    # ------------------------------------------------------------------
    # cache / residuals
    # ------------------------------------------------------------------
    def build_cache(self, _data_unused=None, **kw) -> Dict[str, Any]:
        provider_cache = self.provider.build_cache((self.x_latent, self._y0, None), **kw)
        f = self._latent_values(provider_cache)
        mu_raw = self.operator.matvec(f)
        mu = self.family.mu_guard(mu_raw)
        # rows pinned by the domain guard have a locally constant residual: the
        # linearization must see a zero derivative there or FD and JVP disagree
        mu_active = (mu == mu_raw).to(mu.dtype)
        r = self.family.residuals(self.y_obs, mu)
        rdtype = self.x_latent.real.dtype if self.x_latent.is_complex() else self.x_latent.dtype
        target_sigma = torch.ones(
            self._n_res_rows, self._O, device=self.x_latent.device, dtype=rdtype
        )
        return {
            "provider": provider_cache,
            "x": self.x_latent,
            "y": self.y_obs,
            "y_sigma": None,
            "O": self._O,
            "S": 1,
            "Pseg": self.num_parameters(),
            "SegmentedModel": False,
            "target_sigma": target_sigma,
            "f_latent": f.detach(),
            "mu": mu.detach(),
            "mu_active": mu_active.detach(),
            "r": r.detach(),
            "_base_shape": (int(self.x_latent.shape[0]), self._O),
        }

    def residuals(self, cache, data=None, track_grad: bool = False):
        if track_grad:
            f = self._latent_values(cache["provider"], track_grad=True)
            mu = self.family.mu_guard(self.operator.matvec(f))
            return self.family.residuals(self.y_obs, mu)
        return cache["r"]

    def residuals_lm(self, _p, _model_fn, _data, track_grad: bool = False):
        cache = self.build_cache(None)
        return self.residuals(cache, None, track_grad=track_grad)

    def deviance(self, cache: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """True deviance (-2 log L + const) at the cache point."""
        if cache is None:
            cache = self.build_cache(None)
        return self.family.deviance(cache["y"], cache["mu"])

    def segment_observability(self, cache: Optional[Dict[str, Any]] = None, *, columns: str = "amplitude"):
        """Observed-space column energy chi2_s per segment (see observation_growth)."""
        from nestynet.adaptors.observation_growth import segment_observability

        return segment_observability(self, cache, columns=columns)

    # ------------------------------------------------------------------
    # linearization: jvp / vjp / jacobian
    # ------------------------------------------------------------------
    def jvp(self, cache, v, out_dim: Optional[int] = None):
        jfv_neg = self.provider.jvp(cache["provider"], v, out_dim=None)  # -J_f v
        if jfv_neg.ndim == 1:
            jfv_neg = jfv_neg.unsqueeze(-1)
        dmu = self.operator.matvec(-jfv_neg) * cache["mu_active"]  # A J_f v, guard-masked
        dr = self.family.dres(cache["y"], cache["mu"], dmu)
        if out_dim is not None:
            return dr[:, int(out_dim)]
        return dr

    def _cotangent_matrix(self, cache, w, out_dim: Optional[int]) -> torch.Tensor:
        w_t = torch.as_tensor(w, device=self.x_latent.device)
        if out_dim is not None:
            w_full = torch.zeros(
                self._n_res_rows, self._O, device=w_t.device, dtype=w_t.dtype
            )
            w_full[:, int(out_dim)] = w_t.reshape(-1)
            return w_full
        return w_t.reshape(self._n_res_rows, self._O)

    def vjp(self, cache, w, out_dim: Optional[int] = None, **kwargs):
        w_full = self._cotangent_matrix(cache, w, out_dim)
        u_mu = self.family.dres_adjoint(cache["y"], cache["mu"], w_full)  # (M, O)
        u_lat = self.operator.rmatvec(u_mu * cache["mu_active"])  # (Q, O)
        g = self.provider.vjp(cache["provider"], u_lat, out_dim=None, **kwargs)
        return -torch.as_tensor(g).reshape(-1)

    def jacobian(self, cache, out_dim: Optional[int] = None):
        """Residual Jacobian, shape (rows, O, P) (or (rows, 1, P) for out_dim)."""
        P = self.num_parameters()
        child = self.provider
        child_cache = cache["provider"]

        if self._O == 1 and callable(getattr(child, "jacobian", None)):
            Jr = child.jacobian(child_cache, out_dim=None)  # residual semantics
            if Jr.ndim == 2:
                Jr = Jr.unsqueeze(1)
            J_f = -Jr[:, 0, :]  # (Q, P)
            dmu = self.operator.matvec(J_f) * cache["mu_active"]  # (M, P), guard-masked
            dr = self.family.dres(cache["y"], cache["mu"], dmu.unsqueeze(1))  # (rows, 1, P)
            J = dr
        else:
            dt = self.x_latent.dtype
            eye = torch.eye(P, device=self.x_latent.device, dtype=dt)
            J = torch.empty(
                self._n_res_rows, self._O, P, device=self.x_latent.device, dtype=dt
            )
            for i in range(P):
                J[..., i] = self.jvp(cache, eye[i], out_dim=None)
        if out_dim is not None:
            return J[:, int(out_dim) : int(out_dim) + 1, :].contiguous()
        return J.contiguous()

    def dense_jacobian(self, cache=None, *_, dtype=None, device=None, **__):
        if not isinstance(cache, dict):
            cache = self.build_cache(None)
        J = self.jacobian(cache, out_dim=None)
        J_flat = J.reshape(-1, self.num_parameters())
        return J_flat.to(device=device or J_flat.device, dtype=dtype or J_flat.dtype)

    def dense(self, cache, out_dim: Optional[int] = None):
        J = self.jacobian(cache, out_dim=out_dim)
        return torch.einsum("rop,roq->opq", J.conj(), J).real if J.is_complex() else torch.einsum(
            "rop,roq->opq", J, J
        )

    def diag(self, cache, out_dim: Optional[int] = None):
        J = self.jacobian(cache, out_dim=out_dim)
        return (J.conj() * J).real.sum(dim=0) if J.is_complex() else (J * J).sum(dim=0)

    # ------------------------------------------------------------------
    # exact curvature (linear-in-mu families only)
    # ------------------------------------------------------------------
    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        if not self.family.linear_in_mu:
            return None
        if not isinstance(self.provider, ExactCurvatureProvider):
            return None
        device = self.x_latent.device
        dtype = self.x_latent.dtype
        if correction_weights is None:
            w_full = torch.ones(self._n_res_rows, self._O, device=device, dtype=dtype)
            if out_dim is not None:
                keep = torch.zeros_like(w_full)
                keep[:, int(out_dim)] = w_full[:, int(out_dim)]
                w_full = keep
        else:
            w_full = self._cotangent_matrix(cache, correction_weights, out_dim)
        u_mu = self.family.dres_adjoint(cache["y"], cache["mu"], w_full)
        u_lat = self.operator.rmatvec(u_mu * cache["mu_active"])
        child_w = -u_lat  # (Q, O); child curvature is of r_child = -f
        if out_dim is not None:
            child_w = child_w[:, int(out_dim)]
        return self.provider.residual_hessian_jvp_from_cache(
            cache["provider"], v, correction_weights=child_w, out_dim=out_dim
        )

    # ------------------------------------------------------------------
    # blocks / epoch plumbing
    # ------------------------------------------------------------------
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        for blk in self.provider.blocks(block_size, shuffle=shuffle):
            b = dict(blk)
            b["owner"] = id(self)
            dm = b.get("dimension_map", None)
            if torch.is_tensor(dm):
                b["dimension_map"] = torch.full_like(dm, -1)
            lm = b.get("linear_mask", None)
            if torch.is_tensor(lm):
                b["linear_mask"] = torch.zeros_like(lm, dtype=torch.bool)
            yield b

    def pre_block(self, *args, **kwargs):
        if hasattr(self.provider, "pre_block"):
            return self.provider.pre_block(*args, **kwargs)
        return None

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)


__all__ = ["ObservationModelProvider"]
