# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Likelihood families expressed as generalized (deviance) residuals.

A :class:`LikelihoodFamily` turns observed data ``y`` and predicted
observables ``mu`` into residuals ``r`` whose squared norm IS the true
objective::

    sum(r**2) == deviance(y, mu) == -2 log L(mu) + const(y)

This is the contract that keeps predictive Levenberg--Marquardt statistically
honest without modification: step acceptance, trust ratios, Armijo
backtracking, quadratic path extrapolation, and the L-BFGS rescue all
evaluate ``Phi = 0.5 * sum(r**2)``, and with deviance residuals a decrease of
``Phi`` is exactly an increase of the likelihood.  Gauss--Newton curvature of
deviance residuals approaches the Fisher information at the optimum.

Families are per-row by construction.  The one sanctioned exception is
correlated *Gaussian* noise: :class:`GaussianFamily` accepts a fixed whitening
operator ``L`` (a :class:`~nestynet.adaptors.response_operators.ResponseOperator`,
typically a sparse or banded Cholesky factor of the inverse noise covariance)
applied across the observed rows, ``r = L (y - mu) / sigma``.  Non-Gaussian
deviances do not commute with such an operator, so the whitener is a
constructor argument of the Gaussian family rather than a composable layer:
the wrong composition is inexpressible.

The linearized contract is a pair of maps at the cache point ``mu``::

    dres(y, mu, dmu)        # directional derivative of r along dmu
    dres_adjoint(y, mu, w)  # adjoint, mapping row cotangents back to mu-space

``dmu`` may carry a trailing stacking dimension ``(M, O, K)`` (used when
assembling dense Jacobians); families must broadcast over it.

``linear_in_mu`` declares that ``r`` is affine in ``mu`` (true for Gaussian).
The observation-model provider uses it to gate exact-curvature delegation;
non-affine families additionally force the wrapped model's amplitude
parameters out of the optimizer's linear-refinement fast path.
"""

from __future__ import annotations

import math

import torch

from nestynet.adaptors.response_operators import ResponseOperator


class LikelihoodFamily:
    """Base class for deviance-residual likelihood families."""

    #: residual is affine in mu (enables exact-curvature delegation and keeps
    #: the optimizer's linear-refinement fast path valid)
    linear_in_mu: bool = False

    def n_rows(self, m: int) -> int:
        """Number of residual rows produced from ``m`` observed rows."""
        return int(m)

    def mu_guard(self, mu: torch.Tensor) -> torch.Tensor:
        """Clamp ``mu`` into the family's domain (identity for Gaussian)."""
        return mu

    def residuals(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def dres(self, y: torch.Tensor, mu: torch.Tensor, dmu: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def dres_adjoint(self, y: torch.Tensor, mu: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def deviance(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        r = self.residuals(y, mu)
        return (r * r).sum()


class GaussianFamily(LikelihoodFamily):
    """Gaussian noise: ``r = L (y - mu) / sigma``.

    Parameters
    ----------
    sigma : float or (M,) or (M, O) tensor, optional
        Per-row noise scale (default 1).
    whitener : ResponseOperator, optional
        Fixed whitening operator ``L`` across observed rows for correlated
        noise (e.g. a Cholesky factor of the inverse covariance).  Applied
        after the diagonal ``sigma`` scaling; residual rows then number
        ``L.num_rows`` rather than ``M``.
    """

    linear_in_mu = True

    def __init__(
        self,
        sigma: float | torch.Tensor | None = None,
        *,
        whitener: ResponseOperator | None = None,
    ) -> None:
        self.sigma = sigma
        self.whitener = whitener

    def n_rows(self, m: int) -> int:
        if self.whitener is not None:
            if int(self.whitener.num_cols) != int(m):
                raise ValueError(
                    f"GaussianFamily whitener acts on {int(self.whitener.num_cols)} rows, "
                    f"but the observation model supplies {int(m)}"
                )
            return int(self.whitener.num_rows)
        return int(m)

    def _apply_inv_sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Divide (M, O) or (M, O, K) by sigma with broadcasting."""
        if self.sigma is None:
            return t
        s = torch.as_tensor(self.sigma, device=t.device, dtype=t.real.dtype if t.is_complex() else t.dtype)
        if s.ndim == 0:
            return t / s.clamp_min(torch.finfo(s.dtype).eps)
        if s.ndim == 1:
            s = s.unsqueeze(-1)  # (M, 1)
        if t.ndim == 3 and s.ndim == 2:
            s = s.unsqueeze(-1)  # broadcast over the stacking dimension
        return t / s.clamp_min(torch.finfo(s.dtype).eps)

    def _apply_whitener(self, t: torch.Tensor) -> torch.Tensor:
        """Apply L along the row axis of (M, O) or (M, O, K)."""
        if self.whitener is None:
            return t
        if t.ndim == 2:
            return self.whitener.matvec(t)
        m, o, k = t.shape
        out = self.whitener.matvec(t.reshape(m, o * k))
        return out.reshape(int(self.whitener.num_rows), o, k)

    def _apply_whitener_adjoint(self, w: torch.Tensor) -> torch.Tensor:
        if self.whitener is None:
            return w
        return self.whitener.rmatvec(w)

    def residuals(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return self._apply_whitener(self._apply_inv_sigma(y - mu))

    def dres(self, y: torch.Tensor, mu: torch.Tensor, dmu: torch.Tensor) -> torch.Tensor:
        del y, mu
        return self._apply_whitener(self._apply_inv_sigma(-dmu))

    def dres_adjoint(self, y: torch.Tensor, mu: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        del y, mu
        return self._apply_inv_sigma(-self._apply_whitener_adjoint(w))


class PoissonFamily(LikelihoodFamily):
    """Poisson counts: signed deviance residuals.

    For counts ``n`` with expected counts ``mu``::

        r = sign(n - mu) * sqrt(2 [mu - n + n log(n / mu)])

    (with the ``0 log 0 = 0`` convention), so that ``sum(r**2)`` is exactly the
    Poisson deviance and ``Phi = 0.5 sum(r**2)`` is the true negative log
    likelihood up to a data-only constant.  Gauss--Newton on these residuals
    approaches Fisher scoring at the optimum: ``dr/dmu -> -1/sqrt(mu)`` as
    ``n -> mu``.

    Numerics: with ``delta = (mu - n)/n`` the residual is evaluated in the
    stable form ``r = -sqrt(n) * delta * sqrt(B(delta))`` where
    ``B(delta) = 2 (delta - log1p(delta)) / delta**2`` (``B -> 1`` as
    ``delta -> 0``), computed by Taylor series below ``series_cutoff``.  The
    exact diagonal derivative is ``dr/dmu = -sqrt(n) / (mu sqrt(B))``, with the
    ``n = 0`` rows handled separately (``r = -sqrt(2 mu)``,
    ``dr/dmu = -1/sqrt(2 mu)``).

    Expected counts must be positive: compose the latent model through
    ``OutputLinkAdaptor(..., ExpLink())`` so that ``mu = A exp(u)``, and keep
    the response operator nonnegative.  ``mu_guard`` floors ``mu`` at
    ``mu_floor`` so that empty predictions with observed counts stay finite.

    The residual is not affine in ``mu`` (``linear_in_mu = False``), so the
    observation-model provider disables exact-curvature delegation and the
    optimizer's amplitude linear-refinement fast path.
    """

    linear_in_mu = False

    def __init__(self, *, mu_floor: float = 1e-12, series_cutoff: float = 1e-3) -> None:
        if mu_floor <= 0.0:
            raise ValueError("PoissonFamily requires mu_floor > 0")
        self.mu_floor = float(mu_floor)
        self.series_cutoff = float(series_cutoff)

    def mu_guard(self, mu: torch.Tensor) -> torch.Tensor:
        return mu.clamp_min(self.mu_floor)

    def _bracket(self, delta: torch.Tensor) -> torch.Tensor:
        """B(delta) = 2 (delta - log1p(delta)) / delta**2, stable at 0."""
        cut = self.series_cutoff
        small = delta.abs() < cut
        d_safe = torch.where(small, torch.full_like(delta, cut), delta)
        direct = 2.0 * (d_safe - torch.log1p(d_safe)) / (d_safe * d_safe)
        d = delta
        series = 1.0 - (2.0 / 3.0) * d + 0.5 * d * d - 0.4 * d * d * d
        return torch.where(small, series, direct)

    def residuals(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        n = torch.as_tensor(y, dtype=mu.dtype, device=mu.device)
        npos = n > 0
        n_safe = torch.where(npos, n, torch.ones_like(n))
        delta = (mu - n_safe) / n_safe
        bracket = self._bracket(delta).clamp_min(0.0)
        r_pos = -torch.sqrt(n_safe) * delta * torch.sqrt(bracket)
        r_zero = -torch.sqrt(2.0 * mu)
        return torch.where(npos, r_pos, r_zero)

    def _dres_dmu(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        n = torch.as_tensor(y, dtype=mu.dtype, device=mu.device)
        npos = n > 0
        n_safe = torch.where(npos, n, torch.ones_like(n))
        delta = (mu - n_safe) / n_safe
        bracket = self._bracket(delta).clamp_min(torch.finfo(mu.dtype).eps)
        d_pos = -torch.sqrt(n_safe) / (mu * torch.sqrt(bracket))
        d_zero = -1.0 / torch.sqrt(2.0 * mu)
        return torch.where(npos, d_pos, d_zero)

    def dres(self, y: torch.Tensor, mu: torch.Tensor, dmu: torch.Tensor) -> torch.Tensor:
        d = self._dres_dmu(y, mu)
        if dmu.ndim == 3 and d.ndim == 2:
            d = d.unsqueeze(-1)
        return d * dmu

    def dres_adjoint(self, y: torch.Tensor, mu: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self._dres_dmu(y, mu) * w


class BinomialFamily(LikelihoodFamily):
    """Binomial counts: signed deviance residuals for k successes of N trials.

    The predicted observable is the per-row success *probability*
    ``mu = p in (0, 1)``; the trial counts ``N`` are fixed data supplied at
    construction.  This is the natural family for injection--recovery
    completeness calibration: inject ``N`` sources per cell, recover ``k``,
    and model ``p = C(x)`` (compose the latent through
    ``OutputLinkAdaptor(..., SigmoidLink())``).

    With ``phat = k/N`` and ``t = mu - phat`` the unit deviance is
    ``d = 2N [phat ln(phat/mu) + (1-phat) ln((1-phat)/(1-mu))] = N t^2 B(t)``
    with ``B -> 1/(phat(1-phat))`` as ``t -> 0``, evaluated by series below a
    cutoff; the signed residual is ``r = -sqrt(N) t sqrt(B)`` and the exact
    diagonal derivative ``dr/dmu = -sqrt(N)/(mu(1-mu) sqrt(B))`` recovers the
    Fisher weight ``-sqrt(N/(p(1-p)))`` at ``k = Np``.  Edge rows ``k = 0``
    and ``k = N`` use the closed forms ``d = -2N log1p(-mu)`` and
    ``d = -2N log(mu)``.
    """

    linear_in_mu = False

    def __init__(
        self,
        trials: float | torch.Tensor,
        *,
        p_floor: float = 1e-9,
        series_cutoff: float = 1e-3,
    ) -> None:
        self.trials = trials
        if p_floor <= 0.0 or p_floor >= 0.5:
            raise ValueError("BinomialFamily requires 0 < p_floor < 0.5")
        self.p_floor = float(p_floor)
        self.series_cutoff = float(series_cutoff)

    def _trials_like(self, mu: torch.Tensor) -> torch.Tensor:
        n = torch.as_tensor(self.trials, device=mu.device, dtype=mu.dtype)
        if n.ndim == 1:
            n = n.unsqueeze(-1)
        return n.expand_as(mu)

    def mu_guard(self, mu: torch.Tensor) -> torch.Tensor:
        return mu.clamp(self.p_floor, 1.0 - self.p_floor)

    def _bracket(self, phat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """B(t) = d / (N t^2), stable at t = 0 (interior rows only)."""
        cut = self.series_cutoff * torch.minimum(phat, 1.0 - phat)
        small = t.abs() < cut
        t_safe = torch.where(small, cut.clamp_min(torch.finfo(t.dtype).tiny), t)
        mu = (phat + t_safe).clamp(self.p_floor, 1.0 - self.p_floor)
        direct = (
            2.0
            * (phat * torch.log(phat / mu) + (1.0 - phat) * torch.log((1.0 - phat) / (1.0 - mu)))
            / (t_safe * t_safe)
        )
        q1, q2 = 1.0 / phat, 1.0 / (1.0 - phat)
        c1 = q1 + q2
        c2 = q2 * q2 - q1 * q1
        c3 = q2**3 + q1**3
        c4 = q2**4 - q1**4
        c5 = q2**5 + q1**5
        series = c1 + t * ((2.0 / 3.0) * c2 + t * (0.5 * c3 + t * ((2.0 / 5.0) * c4 + t * c5 / 3.0)))
        return torch.where(small, series, direct)

    def residuals(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        k = torch.as_tensor(y, dtype=mu.dtype, device=mu.device)
        n = self._trials_like(mu)
        interior = (k > 0) & (k < n)
        phat = torch.where(interior, k / n, torch.full_like(mu, 0.5))
        t = mu - phat
        bracket = self._bracket(phat, t).clamp_min(0.0)
        r_int = -torch.sqrt(n) * t * torch.sqrt(bracket)
        r_zero = -torch.sqrt(-2.0 * n * torch.log1p(-mu))  # k = 0
        r_full = torch.sqrt(-2.0 * n * torch.log(mu))  # k = N
        return torch.where(interior, r_int, torch.where(k <= 0, r_zero, r_full))

    def _dres_dmu(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        k = torch.as_tensor(y, dtype=mu.dtype, device=mu.device)
        n = self._trials_like(mu)
        interior = (k > 0) & (k < n)
        phat = torch.where(interior, k / n, torch.full_like(mu, 0.5))
        t = mu - phat
        eps = torch.finfo(mu.dtype).eps
        bracket = self._bracket(phat, t).clamp_min(eps)
        d_int = -torch.sqrt(n) / (mu * (1.0 - mu) * torch.sqrt(bracket))
        dev_zero = (-2.0 * n * torch.log1p(-mu)).clamp_min(eps)
        d_zero = -n / ((1.0 - mu) * torch.sqrt(dev_zero))
        dev_full = (-2.0 * n * torch.log(mu)).clamp_min(eps)
        d_full = -n / (mu * torch.sqrt(dev_full))
        return torch.where(interior, d_int, torch.where(k <= 0, d_zero, d_full))

    def dres(self, y: torch.Tensor, mu: torch.Tensor, dmu: torch.Tensor) -> torch.Tensor:
        d = self._dres_dmu(y, mu)
        if dmu.ndim == 3 and d.ndim == 2:
            d = d.unsqueeze(-1)
        return d * dmu

    def dres_adjoint(self, y: torch.Tensor, mu: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self._dres_dmu(y, mu) * w


class CensoredGaussianFamily(LikelihoodFamily):
    """Gaussian data with (upper-limit) censored rows.

    Detected rows carry a measured value and behave exactly like
    :class:`GaussianFamily`.  Censored rows carry the *limit* value ``L`` in
    ``y`` and contribute the one-sided likelihood ``P(Y < L) = Phi((L-mu)/sigma)``,
    i.e. the deviance residual

        r = sqrt(-2 log Phi((y - mu)/sigma)) >= 0,

    which vanishes as ``mu`` drops far below the limit and grows like the
    ordinary standardized residual when ``mu`` violates it.  The residual and
    its derivative are evaluated entirely in log space
    (``torch.special.log_ndtr``), exact and branch-free from limit violation
    through deep satisfaction; rows where ``log Phi`` underflows to zero
    (``z`` beyond ~37) have exactly zero residual and derivative.

    ``censored`` is a boolean mask over the observed rows (broadcastable to
    (M, O)).  For lower limits, negate the data and the model output.
    """

    linear_in_mu = False

    def __init__(
        self,
        sigma: float | torch.Tensor | None = None,
        *,
        censored: torch.Tensor,
    ) -> None:
        self.sigma = sigma
        self.censored = torch.as_tensor(censored, dtype=torch.bool)

    def _sigma_like(self, mu: torch.Tensor) -> torch.Tensor:
        if self.sigma is None:
            return torch.ones_like(mu)
        s = torch.as_tensor(self.sigma, device=mu.device, dtype=mu.dtype)
        if s.ndim == 1:
            s = s.unsqueeze(-1)
        return s.clamp_min(torch.finfo(mu.dtype).eps).expand_as(mu)

    def _mask_like(self, mu: torch.Tensor) -> torch.Tensor:
        m = self.censored.to(mu.device)
        if m.ndim == 1:
            m = m.unsqueeze(-1)
        return m.expand_as(mu)

    def residuals(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        s = self._sigma_like(mu)
        z = (y - mu) / s
        dev = (-2.0 * torch.special.log_ndtr(z)).clamp_min(0.0)
        return torch.where(self._mask_like(mu), torch.sqrt(dev), z)

    def _dres_dmu(self, y: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        s = self._sigma_like(mu)
        z = (y - mu) / s
        log_Phi = torch.special.log_ndtr(z)
        dev = -2.0 * log_Phi
        # dr/dmu = phi(z) / (sigma Phi(z) r), assembled in log space so it is
        # exact and branch-free from violation through deep satisfaction
        log_phi = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
        tiny = torch.finfo(mu.dtype).tiny
        log_d = log_phi - log_Phi - torch.log(s) - 0.5 * torch.log(dev.clamp_min(tiny))
        d_cens = torch.where(dev > 0, torch.exp(log_d), torch.zeros_like(mu))
        return torch.where(self._mask_like(mu), d_cens, -1.0 / s)

    def dres(self, y: torch.Tensor, mu: torch.Tensor, dmu: torch.Tensor) -> torch.Tensor:
        d = self._dres_dmu(y, mu)
        if dmu.ndim == 3 and d.ndim == 2:
            d = d.unsqueeze(-1)
        return d * dmu

    def dres_adjoint(self, y: torch.Tensor, mu: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self._dres_dmu(y, mu) * w


__all__ = [
    "LikelihoodFamily",
    "GaussianFamily",
    "PoissonFamily",
    "BinomialFamily",
    "CensoredGaussianFamily",
]
