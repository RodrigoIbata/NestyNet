# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Errors-in-variables (input / x-uncertainty) adaptor.

Ordinary weighted least squares assumes the inputs ``x`` are exact and only the
targets ``y`` carry noise.  When the inputs are themselves uncertain (a per-point
prior ``delta_x ~ N(0, Sigma_x)``), the Gauss--Newton residual should be linearized
in ``(theta, delta_x)`` and the latent input error eliminated each iteration:

    minimize over (h, {delta_x_i})
        sum_i  || y_i - f(x_i, theta) - J_x,i delta_x_i - J_theta,i h ||^2_{Sigma_y,i}
             + delta_x_i^T Sigma_x,i^{-1} delta_x_i .

Eliminating ``delta_x_i`` (a Schur complement / Woodbury identity on the per-point
input block) is *exactly* equivalent to reweighting the ordinary residual by the
effective covariance

    Sigma_eff,i = Sigma_y,i + J_x,i Sigma_x,i J_x,i^T ,      J_x = df/dx ,

recomputed each linearization (``J_x`` depends on ``theta``).  This adaptor injects
that effective weight, reusing NestyNet's analytic input Jacobian ``base.grad`` and
its existing IRLS/heteroscedastic weighting path (the optimizer rebuilds ``W`` from
``cache['target_sigma']`` every linearization, so no optimizer changes are needed).

The equivalence is verified to machine precision against the dense ``[h; delta_x]``
block system in the test-suite.

.. note::
   This is the *effective-variance* level: it propagates the input covariance into
   the residual weight (useful for correct uncertainty propagation and for
   heteroscedastically down-weighting x-error-sensitive points), but because it
   evaluates the model at the *observed* inputs it does **not** correct the input
   point -- for a locally-linear fit the point estimate is unchanged (attenuated,
   the classic errors-in-variables bias).  For full **de-biasing** (orthogonal-
   distance regression, which corrects each input point ``x_i + delta_x_i``) use
   :func:`nestynet.optimizer.fit_errors_in_variables`.

Parameters
----------
base : LAProvider
    The wrapped provider (``SegmentedAdaptor``, ...), providing analytic ``jvp``/
    ``vjp`` and the input Jacobian ``grad``.
sigma_x : float | array | Tensor, optional
    Diagonal input standard deviations.  Accepts a scalar (isotropic), ``[Nx]``
    (per-dimension, shared across points), or ``[B, Nx]`` (per-point).  For a
    full-batch scientific fit the per-point ``[B, Nx]`` form carries the data's own
    x-error bars.
x_cov : Tensor, optional
    Full input covariance, ``[Nx, Nx]`` (shared) or ``[B, Nx, Nx]`` (per-point).
    Takes precedence over ``sigma_x``.
sigma_y_default : float, optional
    Fallback target sigma used when the batch supplies no ``y_sigma`` (default 1).

Notes
-----
If ``sigma_x``/``x_cov`` are not given at construction, per-point ``cache['x_sigma']``
/ ``cache['x_cov']`` are honoured when present, allowing the input uncertainties to
be supplied through the data pipeline.
"""
import torch

from nestynet.adaptors.adaptors import LAProvider


class ErrorsInVariablesAdaptor(torch.nn.Module, LAProvider):
    def __init__(self, base, sigma_x=None, x_cov=None, sigma_y_default=1.0):
        torch.nn.Module.__init__(self)
        self.base = base
        self._sigma_x = None if sigma_x is None else torch.as_tensor(sigma_x)
        self._x_cov = None if x_cov is None else torch.as_tensor(x_cov)
        self.sigma_y_default = float(sigma_y_default)

    # -- attribute fall-through to the wrapped provider (capabilities, flags) --
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def forward(self, x, *a, **k):
        if hasattr(self.base, "model"):
            return self.base.model(x, *a, **k)
        return self.base(x, *a, **k)

    def named_parameters(self, *a, **k):  return self.base.named_parameters(*a, **k)
    def named_buffers(self, *a, **k):     return self.base.named_buffers(*a, **k)
    def num_parameters(self):             return self.base.num_parameters()

    # -- effective-covariance quadratic form  q = J_x Sigma_x J_x^T  [B, O] ----
    def _quad_form(self, Jx, cache):
        B, O, Nx = Jx.shape
        dev, dt = Jx.device, Jx.dtype
        xcov = self._x_cov if self._x_cov is not None else cache.get("x_cov", None)
        if xcov is not None:
            xcov = torch.as_tensor(xcov, device=dev, dtype=dt)
            if xcov.dim() == 2:                       # [Nx, Nx] shared
                return torch.einsum("boi,ij,boj->bo", Jx, xcov, Jx)
            return torch.einsum("boi,bij,boj->bo", Jx, xcov, Jx)      # [B, Nx, Nx]
        sx = self._sigma_x if self._sigma_x is not None else cache.get("x_sigma", None)
        if sx is None:
            return torch.zeros(B, O, device=dev, dtype=dt)
        sx = torch.as_tensor(sx, device=dev, dtype=dt)
        sx2 = (sx * sx).expand(B, Nx) if sx.dim() <= 1 else (sx * sx)  # -> [B, Nx]
        return torch.einsum("boi,bi->bo", Jx * Jx, sx2)

    # -- the only substantive override: inject the effective per-point weight --
    def build_cache(self, data, **kw):
        cache = self.base.build_cache(data, **kw)
        Jx = self.base.grad(cache)                    # [B, O, Nx] = df/dx (memoized)
        q = self._quad_form(Jx, cache)                # [B, O] = J_x Sigma_x J_x^T
        sy = cache.get("target_sigma", None)
        if sy is None:
            sy2 = torch.as_tensor(self.sigma_y_default ** 2, device=q.device, dtype=q.dtype)
            cache["y_sigma_raw"] = torch.full_like(q, float(self.sigma_y_default))
        else:
            sy = torch.as_tensor(sy, device=q.device, dtype=q.dtype)
            sy2 = sy * sy
            if sy2.dim() < q.dim():
                sy2 = sy2.reshape(q.shape[0], *([1] * (q.dim() - 1)))
            cache["y_sigma_raw"] = sy.detach().clone()   # pre-inflation sigma_y
        seff = torch.sqrt(sy2 + q)                    # [B, O] effective sigma
        cache["target_sigma"] = seff
        cache["sample_weights"] = 1.0 / (seff * seff)
        cache["y_sigma"] = seff
        cache["eiv_seff"] = seff
        return cache

    # -- recover the per-point input corrections delta_x for a given theta-step --
    @torch.no_grad()
    def recover_delta_x(self, cache, h):
        """Return the eliminated input corrections ``delta_x`` [B, Nx] for step ``h``.

        Scalar-output, diagonal-``Sigma_x`` case:
            delta_x_i = M_i^{-1} (J_x,i / sigma_y_i^2)(r0_i - J_theta,i h),
            M_i = J_x,i^T J_x,i / sigma_y_i^2 + diag(1/sigma_x_i^2).
        """
        x = cache["x"]
        B, Nx = x.shape[0], x.shape[-1]
        Jx = self.base.grad(cache)                    # [B, O, Nx]
        if Jx.shape[1] != 1:
            raise NotImplementedError("recover_delta_x currently supports scalar output.")
        Jx = Jx[:, 0, :]                              # [B, Nx]
        r0 = (cache["y"] - cache["f"]).reshape(B)     # y - f
        # residual after theta-step (linearized):  r0 - J_theta h = r0 + jvp(h)
        Jth_h = self.base.jvp(cache, torch.as_tensor(h, dtype=x.dtype).reshape(-1)).reshape(B)
        rc = r0 + Jth_h
        sy = cache.get("y_sigma_raw", None)
        # sigma_y before EiV inflation: prefer stored raw, else fall back to 1
        wy = 1.0 / (sy.reshape(B) ** 2) if sy is not None else torch.ones(B, dtype=x.dtype)
        sx = self._sigma_x
        if sx is None:
            raise NotImplementedError("recover_delta_x needs a diagonal sigma_x.")
        sx = torch.as_tensor(sx, dtype=x.dtype)
        sx2 = (sx * sx).expand(B, Nx) if sx.dim() <= 1 else (sx * sx)
        dx = torch.empty(B, Nx, dtype=x.dtype)
        for i in range(B):
            M = torch.outer(Jx[i], Jx[i]) * wy[i] + torch.diag(1.0 / sx2[i])
            dx[i] = torch.linalg.solve(M, Jx[i] * wy[i] * rc[i])
        return dx

    # -- LAProvider defines default bodies for these; delegate explicitly so
    #    they reach the base (as LossAdaptor does). Anything LAProvider does not
    #    define still falls through __getattr__. ------------------------------
    def blocks(self, block_size=None, shuffle=False):
        return self.base.blocks(block_size, shuffle)

    def pre_block(self, *a, **k):
        return self.base.pre_block(*a, **k)

    def residuals(self, cache, data=None, track_grad=False):
        return self.base.residuals(cache, data, track_grad=track_grad)

    def jvp(self, cache, v, out_dim=None):
        return self.base.jvp(cache, v, out_dim)

    def vjp(self, cache, w, out_dim=None):
        return self.base.vjp(cache, w, out_dim)

    def dense_hessian(self, *a, **k):
        return self.base.dense_hessian(*a, **k)

    def dense_jacobian(self, *a, **k):
        return self.base.dense_jacobian(*a, **k)
