# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Gauss-Newton curvature of a converged fit, and Gaussian draws from it.

The central object of the measurement-to-function transport is the fitted
curvature

    H = J^T J + P

built from the *standardized residual* Jacobian
J = diag(1/sigma) dr/dtheta for NestyNet's residual r = y - f at the optimum,
and an optional persistent prior precision P.  Two draw flavors are
supported, and the distinction matters (they coincide only in the
unregularized, full-rank Gaussian limit):

* ``posterior``  -- Cov(dtheta) = H^+.  The Laplace posterior, valid when the
  regularization P is interpreted as a genuine prior.
* ``bootstrap``  -- Cov(dtheta) = H^+ J^T J H^+.  The repeated-experiment
  (parametric bootstrap) sampling covariance of the penalized estimator:
  what refitting perturbed data would return, to linear order.

Transient LM damping is optimizer machinery, not statistical precision, and
must never enter H; always rebuild H from the converged Jacobian.

Near-null curvature directions (parameter gauge directions, dead segments)
are truncated by a relative eigenvalue threshold ``rcond``.  Exact gauge
directions do not move the fitted function, so dropping them is harmless for
any pushforward; genuinely sloppy-but-informative directions that fall below
the threshold are a warning sign that a persistent prior is needed (no
covariance trick can turn an unconstrained direction into a measured one).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = ["Curvature", "StationarityReport"]


@dataclass(frozen=True)
class StationarityReport:
    """First-order adequacy of a fitted point under its reported curvature."""

    stationary: bool
    score: float
    score_rms: float
    standardized_data_correction_rms: float
    parameter_correction_norm: float
    normal_gradient_norm: float
    discarded_gradient_norm: float
    discarded_gradient_fraction: float
    discarded_gradient_ok: bool
    correction_rms_tol: float
    score_rms_tol: float
    discarded_gradient_rtol: float | None
    discarded_gradient_atol: float


class Curvature:
    """Eigendecomposed H = J^T J + P with pseudo-inverse solves and draws.

    Parameters
    ----------
    J:
        Standardized residual Jacobian for ``r = y - f``, shape ``(R, P)``.
        Covariances and symmetric draws are sign-invariant, but the signed
        :meth:`parameter_response_to_data` assumes this residual convention;
        passing a forward Jacobian would reverse that response.
    prior_precision:
        Optional persistent prior precision P: a scalar (isotropic ``alpha*I``),
        a length-``P`` vector (diagonal), or a full ``(P, P)`` matrix.
        Supplying it is a statement that the regularization is a genuine
        prior; leave ``None`` for the unregularized likelihood curvature.
    rcond:
        Relative eigenvalue cutoff; eigenvalues ``<= rcond * lambda_max``
        are truncated (pseudo-inverse behavior along those directions).
    """

    def __init__(self, J: torch.Tensor, prior_precision=None, rcond: float = 1e-12):
        J = torch.as_tensor(J).detach()
        if J.ndim != 2:
            raise ValueError(f"J must be 2-D (R, P); got shape {tuple(J.shape)}")
        self.J = J
        self.n_residuals, self.n_params = int(J.shape[0]), int(J.shape[1])
        self.rcond = float(rcond)
        if math.isnan(self.rcond) or self.rcond < 0.0:
            raise ValueError("rcond must be non-negative and not NaN")

        H = J.T @ J
        if prior_precision is not None:
            H = H + self._prior_matrix(prior_precision)
        self.H = 0.5 * (H + H.T)

        evals, evecs = torch.linalg.eigh(self.H)
        self.evals_all = evals
        self.evecs_all = evecs
        self.lambda_max = float(evals.max().clamp_min(0.0))
        self.lambda_cutoff = (
            math.inf if math.isinf(self.rcond) else self.rcond * self.lambda_max
        )
        keep = evals > self.lambda_cutoff
        self.keep_mask = keep
        self.evals = evals[keep]
        self.evecs = evecs[:, keep]
        self.rank = int(keep.sum())
        self.n_truncated = self.n_params - self.rank

    # ------------------------------------------------------------------
    def _prior_matrix(self, prior_precision) -> torch.Tensor:
        P, dtype, device = self.n_params, self.J.dtype, self.J.device
        if isinstance(prior_precision, (int, float)):
            return float(prior_precision) * torch.eye(P, dtype=dtype, device=device)
        prior = torch.as_tensor(prior_precision, dtype=dtype, device=device)
        if prior.ndim == 1:
            if prior.numel() != P:
                raise ValueError(f"diagonal prior has {prior.numel()} entries; expected {P}")
            return torch.diag(prior)
        if prior.shape != (P, P):
            raise ValueError(f"prior matrix has shape {tuple(prior.shape)}; expected ({P}, {P})")
        return prior

    def _randn(self, *shape, generator=None) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=self.J.dtype, device=self.J.device)

    # ------------------------------------------------------------------
    def solve(self, b: torch.Tensor) -> torch.Tensor:
        """Pseudo-inverse solve ``H^+ b`` for ``b`` of shape ``(P,)`` or ``(P, k)``."""
        b = torch.as_tensor(b, dtype=self.J.dtype, device=self.J.device)
        squeeze = b.ndim == 1
        if squeeze:
            b = b.unsqueeze(1)
        out = self.evecs @ ((self.evecs.T @ b) / self.evals.unsqueeze(1))
        return out.squeeze(1) if squeeze else out

    def stationarity(self, standardized_residual: torch.Tensor, *, prior_gradient=None,
                     correction_rms_tol: float = 1e-3,
                     score_rms_tol: float | None = None,
                     discarded_gradient_rtol: float | None = None,
                     discarded_gradient_atol: float | None = None,
                     ) -> StationarityReport:
        """Measure the remaining Gauss--Newton correction at a fitted point.

        For standardized residual ``r`` and optional gradient of the persistent
        prior, the normal gradient is ``g = J^T r + g_prior``.  The retained
        Gauss--Newton correction is ``h = H^+ g``.  Two complementary,
        dimensionless effects are reported:

        * ``score_rms = sqrt(g^T H^+ g / R)``, the normalized Newton score;
        * ``standardized_data_correction_rms = ||J h|| / sqrt(R)``, the RMS
          first-order change of fitted training predictions in noise-sigma
          units.

        By default, certification requires both function-space effects to be
        below their declared tolerances, while the gradient outside the
        retained numerical-rank subspace is reported as a warning.  Supplying
        ``discarded_gradient_rtol`` turns that warning into an additional gate.
        A roundoff-scale absolute floor then prevents a negligible null-space
        projection from rejecting an otherwise stationary point.

        The score and data effect are invariant under nonsingular linear
        parameter reparameterizations at full rank, or when the retained
        subspace itself is transported consistently.  A fixed relative
        eigencut can select a different subspace after rescaling; the discarded
        gradient fields are therefore numerical-rank warnings, not invariant
        scientific statistics.
        """
        residual = torch.as_tensor(
            standardized_residual, dtype=self.J.dtype, device=self.J.device,
        ).reshape(-1)
        if residual.numel() != self.n_residuals:
            raise ValueError(
                f"standardized_residual has {residual.numel()} entries; "
                f"expected {self.n_residuals}"
            )
        if not bool(torch.isfinite(residual).all()):
            raise ValueError("standardized_residual must be finite")
        correction_rms_tol = float(correction_rms_tol)
        score_rms_tol = (
            correction_rms_tol if score_rms_tol is None else float(score_rms_tol)
        )
        discarded_gradient_rtol = (
            None if discarded_gradient_rtol is None
            else float(discarded_gradient_rtol)
        )
        for name, value in (
            ("correction_rms_tol", correction_rms_tol),
            ("score_rms_tol", score_rms_tol),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if discarded_gradient_rtol is not None and (
            not math.isfinite(discarded_gradient_rtol)
            or discarded_gradient_rtol < 0.0
        ):
            raise ValueError(
                "discarded_gradient_rtol must be finite and non-negative"
            )

        gradient = self.J.T @ residual
        prior_norm = 0.0
        if prior_gradient is not None:
            prior = torch.as_tensor(
                prior_gradient, dtype=self.J.dtype, device=self.J.device,
            ).reshape(-1)
            if prior.numel() != self.n_params:
                raise ValueError(
                    f"prior_gradient has {prior.numel()} entries; expected {self.n_params}"
                )
            if not bool(torch.isfinite(prior).all()):
                raise ValueError("prior_gradient must be finite")
            gradient = gradient + prior
            prior_norm = float(torch.linalg.vector_norm(prior))

        if discarded_gradient_atol is None:
            reference = max(
                1.0,
                float(torch.linalg.matrix_norm(self.J))
                * float(torch.linalg.vector_norm(residual)) + prior_norm,
            )
            discarded_gradient_atol = (
                100.0 * torch.finfo(self.J.dtype).eps * reference
            )
        else:
            discarded_gradient_atol = float(discarded_gradient_atol)
            if not math.isfinite(discarded_gradient_atol) or discarded_gradient_atol < 0.0:
                raise ValueError(
                    "discarded_gradient_atol must be finite and non-negative"
                )

        correction = self.solve(gradient)
        projected = self.evecs @ (self.evecs.T @ gradient)
        discarded = gradient - projected
        gradient_norm = float(torch.linalg.vector_norm(gradient))
        discarded_norm = float(torch.linalg.vector_norm(discarded))
        discarded_fraction = 0.0 if gradient_norm == 0.0 else discarded_norm / gradient_norm
        score_sq = float(torch.dot(gradient, correction))
        # Tiny negative roundoff can occur at an exactly stationary point.
        score = math.sqrt(max(score_sq, 0.0))
        root_rows = math.sqrt(max(1, self.n_residuals))
        score_rms = score / root_rows
        data_correction_rms = float(torch.linalg.vector_norm(self.J @ correction)) / root_rows
        discarded_ok = (
            discarded_gradient_rtol is None
            or (
                discarded_fraction <= discarded_gradient_rtol
                or discarded_norm <= discarded_gradient_atol
            )
        )
        stationary = (
            score_rms <= score_rms_tol
            and data_correction_rms <= correction_rms_tol
            and discarded_ok
        )
        return StationarityReport(
            stationary=stationary,
            score=score,
            score_rms=score_rms,
            standardized_data_correction_rms=data_correction_rms,
            parameter_correction_norm=float(torch.linalg.vector_norm(correction)),
            normal_gradient_norm=gradient_norm,
            discarded_gradient_norm=discarded_norm,
            discarded_gradient_fraction=discarded_fraction,
            discarded_gradient_ok=discarded_ok,
            correction_rms_tol=correction_rms_tol,
            score_rms_tol=score_rms_tol,
            discarded_gradient_rtol=discarded_gradient_rtol,
            discarded_gradient_atol=discarded_gradient_atol,
        )

    def scalar_variance(self, m: torch.Tensor, flavor: str = "posterior") -> float:
        """One-solve variance of a linearized scalar compression.

        For gradient ``m = dM/dtheta``, ``flavor='posterior'`` returns
        ``m^T H^+ m``.  ``flavor='bootstrap'`` returns the repeated-experiment
        variance ``m^T H^+ J^T J H^+ m = ||J H^+ m||^2``.  The latter is one
        curvature solve followed by a data-Jacobian product; neither path
        forms a dense covariance.
        """
        m = torch.as_tensor(m, dtype=self.J.dtype, device=self.J.device).reshape(-1)
        h = self.solve(m)
        if flavor == "posterior":
            coeff = self.evecs.T @ m
            return float((coeff.square() / self.evals).sum())
        if flavor == "bootstrap":
            return float((self.J @ h).square().sum())
        raise ValueError(f"unknown flavor {flavor!r}; use 'posterior' or 'bootstrap'")

    def scalar_variance_path(self, m: torch.Tensor, rconds, flavor: str = "posterior"):
        """Audit a scalar variance over curvature cutoffs without refactorizing.

        Each returned record contains ``rcond``, retained ``rank``, the
        absolute eigenvalue ``cutoff``, ``variance``, and ``std``.  This is a
        sensitivity diagnostic, not an automatic rank selector: a plateau is
        evidence of cutoff stability, while a jump identifies scientifically
        material weak directions that require a prior, a tangent-validity
        assessment, or explicit reporting.
        """
        if flavor not in ("posterior", "bootstrap"):
            raise ValueError(f"unknown flavor {flavor!r}; use 'posterior' or 'bootstrap'")
        m = torch.as_tensor(m, dtype=self.J.dtype, device=self.J.device).reshape(-1)
        records = []
        for value in rconds:
            rcond = float(value)
            if math.isnan(rcond) or rcond < 0.0:
                raise ValueError("rcond values must be non-negative and not NaN")
            cutoff = math.inf if math.isinf(rcond) else rcond * self.lambda_max
            keep = self.evals_all > cutoff
            rank = int(keep.sum())
            if rank:
                evals = self.evals_all[keep]
                evecs = self.evecs_all[:, keep]
                coeff = evecs.T @ m
                h = evecs @ (coeff / evals)
            else:
                coeff = torch.empty(0, dtype=m.dtype, device=m.device)
                evals = torch.empty(0, dtype=m.dtype, device=m.device)
                h = torch.zeros_like(m)
            if flavor == "posterior":
                variance = float((coeff.square() / evals).sum())
            else:
                variance = float((self.J @ h).square().sum())
            records.append({
                "rcond": rcond,
                "rank": rank,
                "cutoff": cutoff,
                "variance": variance,
                "std": variance ** 0.5,
            })
        return records

    # ------------------------------------------------------------------
    def sample(self, n: int, flavor: str = "posterior", generator=None) -> torch.Tensor:
        """Draw ``n`` parameter perturbations dtheta, shape ``(n, P)``."""
        if flavor == "posterior":
            return self.sample_posterior(n, generator=generator)
        if flavor == "bootstrap":
            return self.sample_bootstrap(n, generator=generator)
        raise ValueError(f"unknown flavor {flavor!r}; use 'posterior' or 'bootstrap'")

    def sample_posterior(self, n: int, generator=None) -> torch.Tensor:
        """Draws with ``Cov(dtheta) = H^+`` (Laplace posterior)."""
        xi = self._randn(n, self.rank, generator=generator)
        return (xi / self.evals.sqrt()) @ self.evecs.T

    def sample_bootstrap(self, n: int, generator=None) -> torch.Tensor:
        """Draws ``dtheta = H^+ J^T eps`` with ``Cov = H^+ J^T J H^+`` (repeated experiment)."""
        eps = self._randn(n, self.n_residuals, generator=generator)
        return self.solve(self.J.T @ eps.T).T

    def parameter_factor(self, flavor: str = "posterior") -> torch.Tensor:
        """Return ``Q`` such that ``dtheta = Q xi`` has the requested covariance.

        Posterior: ``Q = V Lambda^-1/2`` on the retained curvature subspace.
        Bootstrap: ``Q = H^+ J^T``.  The columns are the input-noise-to-
        parameter transport used by the weighted function-space SVD.
        """
        if flavor == "posterior":
            return self.evecs / self.evals.sqrt().unsqueeze(0)
        if flavor == "bootstrap":
            return self.solve(self.J.T)
        raise ValueError(f"unknown flavor {flavor!r}; use 'posterior' or 'bootstrap'")

    def parameter_response_to_data(self, standardized_delta: torch.Tensor) -> torch.Tensor:
        """Signed parameter response to a standardized measurement perturbation.

        NestyNet adaptors store the residual Jacobian ``J_r = -J_f`` for
        residuals ``r = y - f``. Implicit differentiation therefore gives
        ``dtheta = -H^+ J_r^T d(y/sigma)``. The minus sign is invisible in
        covariance draws but is essential when comparing a particular data
        perturbation with a finite-difference refit.
        """
        delta = torch.as_tensor(
            standardized_delta, dtype=self.J.dtype, device=self.J.device
        ).reshape(-1)
        if delta.numel() != self.n_residuals:
            raise ValueError(
                f"standardized_delta has {delta.numel()} entries; "
                f"expected {self.n_residuals}"
            )
        return -self.solve(self.J.T @ delta)

    # ------------------------------------------------------------------
    # Dense covariances: diagnostics and tests only (small P).
    def posterior_cov(self) -> torch.Tensor:
        return self.evecs @ torch.diag(1.0 / self.evals) @ self.evecs.T

    def bootstrap_cov(self) -> torch.Tensor:
        B = self.solve(self.J.T)  # (P, R)
        return B @ B.T

    def spectrum_report(self) -> str:
        ev = self.evals
        if not self.rank:
            return (
                f"Curvature: P={self.n_params}, rank=0 "
                f"({self.n_truncated} direction(s) truncated at rcond={self.rcond:g}, "
                f"absolute cutoff={self.lambda_cutoff:.3e})"
            )
        return (
            f"Curvature: P={self.n_params}, rank={self.rank} "
            f"({self.n_truncated} direction(s) truncated at rcond={self.rcond:g}), "
            f"absolute cutoff={self.lambda_cutoff:.3e}, "
            f"eigenvalue range [{float(ev.min()):.3e}, {float(ev.max()):.3e}]"
        )
