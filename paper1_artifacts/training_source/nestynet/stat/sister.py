# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Generative sister model of a converged NestyNet fit.

Given a fitted model and the data it was fitted to, the sister draws
*coherent* plausible latent functions (an entire curve per draw, all sharing
one parameter perturbation), rather than decorating pointwise error bars.
Any scientific compression M(theta) -- an enclosed mass, a derivative, an
integral -- then acquires an uncertainty distribution by pushing the draws
through the same deterministic pipeline that produced the point estimate:

    sister = SisterModel.from_fit(model, X, Y, sigma)
    M_samples = sister.push(lambda predict: r0 * predict(r0_pt)[0] ** 2 / G)

Two draw flavors (see :mod:`nestynet.stat.curvature`): ``posterior`` for the
Laplace posterior, ``bootstrap`` for the repeated-experiment sampling
distribution.  Draws are exact under the local Gaussian (Laplace)
approximation; validating against full perturbed-data refits (the nonlinear
gold standard) is deliberately kept a separate, more expensive step.

Ordering note: parameter draws and prediction Jacobians live in the
adaptor-facing OSTP order; the model's native flat vector is TSOP.  All
conversions happen internally through ``bm.all_global_map``.
"""

from __future__ import annotations

import math
import operator
from contextlib import contextmanager

import numpy as np
import torch

import nestynet
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp

from .curvature import Curvature

__all__ = ["SisterModel", "interval", "weak_scale_prior"]


def weak_scale_prior(model, tau_rel: float = 0.3, tau_abs: float = 1e-3) -> torch.Tensor:
    """Diagonal prior precision (OSTP order) from per-parameter scales.

    A lightweight stand-in for paper I's evidence-selected gauge-aware
    priors: each trainable entry gets prior std
    ``sqrt((tau_rel * |theta_j|)^2 + tau_abs^2)`` -- a statement that
    parameters should stay within a relative factor of their fitted
    magnitude.  This is weak where the data speak (data curvature dwarfs
    these precisions along constrained directions) and bounds the near-gauge
    directions whose data curvature is essentially zero.  Those directions
    are genuinely unresolved; bounding them is a modeling statement, which is
    why this helper is explicit rather than a hidden default.
    """
    bm = model.base_model
    pieces = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        theta = p.detach().reshape(-1)
        prec = 1.0 / ((tau_rel * theta) ** 2 + tau_abs**2)
        pieces.append(prec)
    prec_tsop = torch.cat(pieces)
    return tsop_to_ostp(prec_tsop, bm)


def interval(samples, level: float = 0.68):
    """(median, lo, hi) equal-tail interval from 1-D samples."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    half = 100.0 * (1.0 - level) / 2.0
    lo, med, hi = np.percentile(samples, [half, 50.0, 100.0 - half])
    return med, lo, hi


class SisterModel:
    """Coherent function-draw generator built on the fitted curvature.

    Construct with :meth:`from_fit` immediately after LM convergence.  The
    sister never mutates the fitted state permanently: every perturbed
    evaluation restores the fitted parameters, including on exceptions.
    """

    def __init__(self, model, curvature: Curvature, theta_tsop_hat: torch.Tensor,
                 flavor: str = "posterior"):
        self.model = model
        self.bm = model.base_model
        self.curvature = curvature
        self.flavor = flavor
        self.theta_tsop_hat = theta_tsop_hat.detach().clone()
        self.theta_ostp_hat = tsop_to_ostp(self.theta_tsop_hat, self.bm)
        self._trainable = [p for p in model.parameters() if p.requires_grad]
        n_flat = sum(p.numel() for p in self._trainable)
        if n_flat != self.theta_tsop_hat.numel():
            raise ValueError(
                f"flat parameter count mismatch: {n_flat} trainable vs "
                f"{self.theta_tsop_hat.numel()} in snapshot"
            )
        self._adaptor = nestynet.adaptors.SegmentedAdaptor(model)

    # ------------------------------------------------------------------
    @classmethod
    def from_fit(cls, model, X, Y, sigma=None, *, prior_precision=None,
                 flavor: str = "posterior", rcond: float = 1e-12) -> "SisterModel":
        """Build the sister from a converged fit and its training data.

        ``X``, ``Y``, ``sigma`` must be the tensors the model was fitted to
        (``sigma`` per-point 1-sigma uncertainties; ``None`` for unit weights).
        ``prior_precision`` is the persistent prior P, if the fit used one --
        never pass LM damping here.
        """
        if flavor not in ("posterior", "bootstrap"):
            raise ValueError(f"unknown flavor {flavor!r}")
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        J = adaptor.dense_jacobian((X, Y, None))  # (R, P), OSTP columns, raw rows
        if sigma is not None:
            sig = torch.as_tensor(sigma, dtype=J.dtype, device=J.device).reshape(-1)
            if sig.numel() != J.shape[0]:
                raise ValueError(
                    f"sigma has {sig.numel()} entries; expected {J.shape[0]} residual rows"
                )
            J = J / sig.unsqueeze(1)
        curvature = Curvature(J, prior_precision=prior_precision, rcond=rcond)
        theta_tsop = torch.cat(
            [p.detach().reshape(-1) for p in model.parameters() if p.requires_grad]
        )
        return cls(model, curvature, theta_tsop, flavor=flavor)

    @classmethod
    def from_errors_in_variables_fit(
        cls, model, X, Y, *, sigma_y, delta_x, sigma_x=None, x_cov=None,
        prior_precision=None, flavor: str = "posterior", rcond: float = 1e-12,
    ) -> "SisterModel":
        """Build the sister from a converged errors-in-variables (ODR) fit.

        When the inputs carry measurement error, the parameters are not
        constrained as tightly as a fixed-abscissa fit implies: some of each
        residual can be absorbed by moving the observation instead of by moving
        the function.  The correct parameter curvature is therefore the
        Schur-reduced one,

            H~ = H_tt - H_tx H_xx^-1 H_xt   <=   H_tt ,

        and building a sister from ``H_tt`` **understates every derived
        uncertainty**.  For per-datum latent inputs the reduction is exactly a
        reweighting, ``w_eff = 1 / (sigma_y^2 + grad_x f Sigma_x grad_x f^T)``,
        so ``J~ = sqrt(w_eff) J`` satisfies ``J~^T J~ = H~`` and the existing
        eigendecomposition path is reused unchanged.

        The Jacobian is evaluated at the *corrected* inputs ``X + delta_x``,
        which is where the fit's residuals are stationary.

        Parameters
        ----------
        X, Y : Tensor              the observed data the model was fitted to.
        sigma_y : scalar | [B]     declared output uncertainties.
        delta_x : Tensor [B, Nx]   fitted input corrections, i.e. the
                                   ``delta_x`` returned by
                                   :func:`~nestynet.optimizer.fit_errors_in_variables`.
        sigma_x : scalar | [Nx] | [B,Nx]   declared diagonal input std, OR
        x_cov   : [Nx,Nx] | [B,Nx,Nx]      declared full input covariance.

        Notes
        -----
        This is the uncertainty *in the fitted function*.  It does not include
        the extra spread of a prediction at a newly measured query point that
        carries its own input error; see :meth:`input_error_variance` for that
        term, which must be added deliberately rather than folded in here.

        ``Sigma_x`` is a declared measurement model, never estimated from the
        residuals.
        """
        from nestynet.optimizer.elimination import LatentInputBlock
        from nestynet.optimizer.errors_in_variables import build_input_covariance

        if flavor not in ("posterior", "bootstrap"):
            raise ValueError(f"unknown flavor {flavor!r}")
        if int(getattr(model.base_model, "Nout_size", 1)) != 1:
            raise NotImplementedError(
                "errors-in-variables sister currently supports scalar-output models"
            )

        X = torch.as_tensor(X)
        B, Nx = int(X.shape[0]), int(X.shape[1])
        dtype, device = X.dtype, X.device

        corrections = torch.as_tensor(delta_x, dtype=dtype, device=device)
        if tuple(corrections.shape) != (B, Nx):
            raise ValueError(
                f"delta_x must be [{B}, {Nx}]; got {tuple(corrections.shape)}"
            )
        X_star = X + corrections

        sig = torch.as_tensor(sigma_y, dtype=dtype, device=device).reshape(-1)
        if sig.numel() == 1:
            sig = sig.expand(B)
        if sig.numel() != B:
            raise ValueError(f"sigma_y has {sig.numel()} entries; expected {B}")

        cov = build_input_covariance(sigma_x, x_cov, B, Nx, device, dtype)
        Y_col = torch.as_tensor(Y, dtype=dtype, device=device).reshape(B, -1)

        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        grad_x = adaptor.grad(adaptor.build_cache((X_star, Y_col, None)))[:, 0, :]
        block = LatentInputBlock(
            grad_x=grad_x,
            weights=1.0 / (sig * sig),
            x_cov=cov,
            delta_x=corrections,
        )
        w_eff = block.reduced_weight_vector()

        J = adaptor.dense_jacobian((X_star, Y_col, None))  # (R, P), OSTP columns
        if J.shape[0] != B:
            raise ValueError(
                f"expected {B} residual rows for a scalar-output errors-in-variables "
                f"sister; got {J.shape[0]}"
            )
        J = J * torch.sqrt(w_eff).unsqueeze(1)

        curvature = Curvature(J, prior_precision=prior_precision, rcond=rcond)
        theta_tsop = torch.cat(
            [p.detach().reshape(-1) for p in model.parameters() if p.requires_grad]
        )
        return cls(model, curvature, theta_tsop, flavor=flavor)

    # ------------------------------------------------------------------
    # Parameter loading (TSOP flat -> trainable tensors, in place).
    def _load_tsop(self, theta_tsop: torch.Tensor) -> None:
        pointer = 0
        with torch.no_grad():
            for p in self._trainable:
                n = p.numel()
                p.copy_(theta_tsop[pointer:pointer + n].reshape_as(p))
                pointer += n

    @contextmanager
    def perturbed(self, dtheta_ostp: torch.Tensor):
        """Context manager: model evaluated at theta_hat + dtheta (OSTP), then restored."""
        theta = ostp_to_tsop(self.theta_ostp_hat + dtheta_ostp, self.bm)
        try:
            self._load_tsop(theta)
            yield self._predict
        finally:
            self._load_tsop(self.theta_tsop_hat)

    def _predict(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(x).detach()

    # ------------------------------------------------------------------
    def param_draws(self, n: int, generator=None) -> torch.Tensor:
        """``(n, P)`` OSTP parameter perturbations in the sister's flavor."""
        return self.curvature.sample(n, flavor=self.flavor, generator=generator)

    def _query_cache(self, Xq: torch.Tensor):
        nout = int(getattr(self.bm, "Nout_size", 1))
        y_dummy = torch.zeros(Xq.shape[0], nout, dtype=Xq.dtype, device=Xq.device)
        return self._adaptor.build_cache((Xq, y_dummy, None))

    def prediction_jacobian(self, Xq: torch.Tensor) -> torch.Tensor:
        """Analytic J_f = df(Xq)/dtheta, shape ``(B*O, P)``, OSTP columns."""
        Xq = torch.as_tensor(
            Xq, dtype=self.theta_tsop_hat.dtype, device=self.theta_tsop_hat.device
        )
        Jf = self.bm.analytic_jacobian_from_cache(self._query_cache(Xq), out_dim=None)
        return Jf.detach().reshape(-1, Jf.shape[-1])  # (B*O, P)

    def prediction_gradient_jacobian(self, Xq: torch.Tensor) -> torch.Tensor:
        """Analytic d(grad_x f)/dtheta, shape ``(B*O*Nx, P)``, OSTP columns.

        Lets derivative-bearing compressions (frequencies, densities, Oort
        constants) ride the same linear pushforward as the function values:
        each coherent draw carries a coherent input gradient.
        """
        Xq = torch.as_tensor(
            Xq, dtype=self.theta_tsop_hat.dtype, device=self.theta_tsop_hat.device
        )
        Jg = self.bm.grad_analytic_jacobian_from_cache(self._query_cache(Xq),
                                                       out_dim=None)  # (B, O, Nx, P)
        return Jg.detach().reshape(-1, Jg.shape[-1])

    def input_error_variance(self, Xq: torch.Tensor, x_cov) -> torch.Tensor:
        """Extra predictive variance from input error at *new* query points.

        The sister's own bands answer "given these data, what is the function".
        A prediction at a freshly measured point carries a second, independent
        contribution: the query abscissa is itself uncertain, so

            var_total(x) = var_sister(x) + grad_x f(x) Sigma_x(x) grad_x f(x)^T .

        This method returns only the second term, ``[B]``, so it must be added
        deliberately.  It is kept separate because folding it in would inflate
        every curve band by an amount depending on a query-point error model
        the sister was never told about, and because the two terms answer
        different questions.

        ``x_cov`` is the declared covariance of the *query* points: ``[Nx, Nx]``
        shared, or ``[B, Nx, Nx]`` per point.
        """
        from nestynet.optimizer.errors_in_variables import build_input_covariance

        if int(getattr(self.bm, "Nout_size", 1)) != 1:
            raise NotImplementedError("input_error_variance supports scalar outputs")
        Xq = torch.as_tensor(
            Xq, dtype=self.theta_tsop_hat.dtype, device=self.theta_tsop_hat.device
        )
        B, Nx = int(Xq.shape[0]), int(Xq.shape[1])
        cov = build_input_covariance(None, x_cov, B, Nx, Xq.device, Xq.dtype)
        grad_x = self._adaptor.grad(self._query_cache(Xq))[:, 0, :]  # (B, Nx)
        return torch.einsum("bi,bij,bj->b", grad_x, cov, grad_x).clamp_min(0.0)

    # ------------------------------------------------------------------
    def function_draws(self, Xq: torch.Tensor, n: int = 1000, mode: str = "linear",
                       generator=None) -> torch.Tensor:
        """``n`` coherent function draws on query points, shape ``(n, B)``.

        ``mode='linear'`` pushes draws through the analytic prediction
        Jacobian (fast; exact within the tangent approximation).
        ``mode='nonlinear'`` re-evaluates the model at each perturbed
        parameter vector (captures curvature of theta -> f, still local in
        the argmin map).  Scalar-output models only.
        """
        if int(getattr(self.bm, "Nout_size", 1)) != 1:
            raise NotImplementedError("function_draws currently supports scalar outputs")
        Xq = torch.as_tensor(Xq, dtype=self.theta_tsop_hat.dtype)
        draws = self.param_draws(n, generator=generator)
        fhat = self._predict(Xq).reshape(-1)
        if mode == "linear":
            Jf = self.prediction_jacobian(Xq)  # (B, P)
            return fhat.unsqueeze(0) + draws @ Jf.T
        if mode == "nonlinear":
            out = torch.empty(n, fhat.numel(), dtype=fhat.dtype)
            for i in range(n):
                with self.perturbed(draws[i]) as predict:
                    out[i] = predict(Xq).reshape(-1)
            return out
        raise ValueError(f"unknown mode {mode!r}; use 'linear' or 'nonlinear'")

    def push(self, compression, n: int = 1000, mode: str = "linear",
             generator=None) -> np.ndarray:
        """Push ``n`` draws through an arbitrary scientific compression.

        ``compression(predict)`` receives a callable ``predict(x) -> tensor``
        and returns a scalar or array; the stacked results (shape
        ``(n, ...)``) are the marginal distribution of the derived quantity
        -- what an MCMC chain would give, without a chain.

        ``mode='linear'`` (default) evaluates each draw as the function-space
        sister ``F_z = fhat + J_f dtheta`` via the analytic prediction
        Jacobian.  The compression's own nonlinearity is fully retained;
        only the theta -> f map is linearized, which also keeps unresolved
        near-gauge parameter directions from leaving the tangent regime.
        ``mode='nonlinear'`` re-evaluates the full model at each perturbed
        parameter vector -- meaningful only when every retained curvature
        direction is genuinely data-constrained (or pinned by a prior), and
        best validated against full perturbed-data refits.
        """
        draws = self.param_draws(n, generator=generator)
        results = []
        if mode == "linear":
            if int(getattr(self.bm, "Nout_size", 1)) != 1:
                raise NotImplementedError("linear push currently supports scalar outputs")
            cache: dict = {}

            def make_predict(dtheta):
                def predict(x):
                    x = torch.as_tensor(x, dtype=self.theta_tsop_hat.dtype)
                    key = (tuple(x.shape), x.detach().cpu().numpy().tobytes())
                    if key not in cache:
                        cache[key] = (self._predict(x).reshape(-1),
                                      self.prediction_jacobian(x))
                    fhat, Jf = cache[key]
                    return (fhat + Jf @ dtheta).reshape(-1, 1)
                return predict

            for i in range(n):
                value = compression(make_predict(draws[i]))
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                results.append(np.asarray(value, dtype=float))
        elif mode == "nonlinear":
            for i in range(n):
                with self.perturbed(draws[i]) as predict:
                    value = compression(predict)
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                results.append(np.asarray(value, dtype=float))
        else:
            raise ValueError(f"unknown mode {mode!r}; use 'linear' or 'nonlinear'")
        return np.stack(results, axis=0)

    def scalar_std_from_gradient(self, m_ostp: torch.Tensor, *, flavor: str | None = None) -> float:
        """One-solve linearized std of a scalar with OSTP gradient ``dM/dtheta``.

        By default the calculation follows the sister's draw flavor.  Pass an
        explicit flavor to compare the conditional Laplace posterior with the
        repeated-experiment variance from the same fitted curvature.
        """
        selected = self.flavor if flavor is None else flavor
        return float(np.sqrt(self.curvature.scalar_variance(m_ostp, flavor=selected)))

    def transport_measurement_perturbation(self, Xq: torch.Tensor,
                                           standardized_delta: torch.Tensor,
                                           *, input_gradient: bool = False) -> torch.Tensor:
        """Apply the signed measurement-to-function transport at query points.

        ``standardized_delta`` is a perturbation of the whitened measurements
        in training-residual row order. The return is the flattened response
        of function values, or of their input gradients when requested.
        """
        dtheta = self.curvature.parameter_response_to_data(standardized_delta)
        J = (self.prediction_gradient_jacobian(Xq) if input_gradient
             else self.prediction_jacobian(Xq))
        return J @ dtheta

    def transport_adjoint(self, Xq: torch.Tensor, function_cotangent: torch.Tensor,
                          *, input_gradient: bool = False) -> torch.Tensor:
        """Apply the Euclidean adjoint of the signed measurement transport.

        This maps a cotangent on query values (or input gradients) back to the
        standardized measurement rows and is useful for operator SVD/Lanczos
        implementations and dot-product tests.
        """
        J = (self.prediction_gradient_jacobian(Xq) if input_gradient
             else self.prediction_jacobian(Xq))
        w = torch.as_tensor(
            function_cotangent, dtype=J.dtype, device=J.device
        ).reshape(-1)
        if w.numel() != J.shape[0]:
            raise ValueError(
                f"function_cotangent has {w.numel()} entries; expected {J.shape[0]}"
            )
        return -(self.curvature.J @ self.curvature.solve(J.T @ w))

    # ------------------------------------------------------------------
    def tangent_adequacy(self, Xq: torch.Tensor, *, chi_min: float = 1.0,
                         effect_atol: float = 0.0) -> dict:
        """Per-direction first- vs second-order response at one posterior sigma.

        For each retained curvature eigendirection ``v_k`` with posterior
        scale ``sigma_k = lambda_k^{-1/2}``, compares the linear function
        response ``lin_k = sigma_k ||J_f v_k||`` against the quadratic
        response ``quad_k = 0.5 ||f(theta+sigma v) + f(theta-sigma v) -
        2 f(theta)||`` (both RMS over the query cloud).  The ratio
        ``chi_k = lin_k / quad_k`` flags tangent-inadequate directions:
        a true gauge direction has both responses negligible, but a weakly
        identified direction with ``chi_k <~ 1`` responds *quadratically*
        within its own posterior scale -- a non-Gaussian effect that the
        linearized sister deliberately does not carry, and that must be
        assessed by refits, higher-order transport, or an explicit prior.

        ``effect_atol`` is an absolute RMS function-effect floor in the units
        of the queried output. Directions with both ``lin`` and ``quad`` at or
        below this floor are classified as negligible rather than being
        flagged from a numerically meaningless ratio.  Material directions
        with ``chi < chi_min`` are flagged, but never silently removed.

        Returns a dict with 1-D tensors ``lambda``, ``sigma``, ``lin``,
        ``quad``, ``chi``, ``material``, ``adequate``, and ``flagged``, ordered
        as the retained eigenvalues (ascending).
        """
        if math.isnan(chi_min) or chi_min <= 0.0:
            raise ValueError("chi_min must be positive and not NaN")
        if math.isnan(effect_atol) or effect_atol < 0.0:
            raise ValueError("effect_atol must be non-negative and not NaN")
        Xq = torch.as_tensor(Xq, dtype=self.theta_tsop_hat.dtype)
        Jf = self.prediction_jacobian(Xq)  # (B, P)
        f0 = self._predict(Xq).reshape(-1)
        cur = self.curvature
        n = cur.rank
        lin = torch.empty(n, dtype=f0.dtype)
        quad = torch.empty(n, dtype=f0.dtype)
        for k in range(n):
            v = cur.evecs[:, k]
            sig = float(cur.evals[k]) ** -0.5
            lin[k] = sig * (Jf @ v).pow(2).mean().sqrt()
            with self.perturbed(sig * v) as predict:
                fp = predict(Xq).reshape(-1)
            with self.perturbed(-sig * v) as predict:
                fm = predict(Xq).reshape(-1)
            quad[k] = 0.5 * (fp + fm - 2.0 * f0).pow(2).mean().sqrt()
        chi = lin / quad.clamp_min(torch.finfo(quad.dtype).tiny)
        material = torch.maximum(lin, quad) > effect_atol
        flagged = material & (chi < chi_min)
        adequate = ~flagged
        return {"lambda": cur.evals.clone(), "sigma": cur.evals.pow(-0.5),
                "lin": lin, "quad": quad, "chi": chi,
                "material": material, "adequate": adequate, "flagged": flagged}

    def effective_dimension(self, Xq: torch.Tensor, epsilon: float = 0.01,
                            *, metric=None) -> int:
        """Smallest K retaining ``1-epsilon`` variance in the anchor metric."""
        epsilon = float(epsilon)
        if not math.isfinite(epsilon) or not 0.0 <= epsilon < 1.0:
            raise ValueError("epsilon must be finite and satisfy 0 <= epsilon < 1")
        s, _ = self.uncertainty_modes(Xq, metric=metric)
        if not s.numel():
            return 0
        frac = torch.cumsum(s**2, dim=0) / (s**2).sum()
        frac[-1] = 1.0
        target = torch.tensor(1.0 - epsilon, dtype=frac.dtype, device=frac.device)
        return int(torch.searchsorted(frac, target).item()) + 1

    # ------------------------------------------------------------------
    def uncertainty_modes(self, Xq: torch.Tensor, n_modes: int | None = None,
                          *, metric=None, return_tangents: bool = False):
        """Weighted uncertainty modes of the fitted function on an anchor cloud.

        Returns ``(s, Psi)``: singular values and orthonormal mode columns
        ``Psi[:, k]`` such that function draws are ``fhat + sum_k s_k z_k
        Psi[:, k]`` with iid standard-normal ``z``.

        ``metric`` defines the anchor-space inner product. It may be a positive
        row-weight vector (diagonal quadrature/mass matrix) or a dense SPD mass
        matrix. With ``W`` denoting that metric, the implementation computes
        ``W^(1/2) T = U diag(s) V^T`` and returns
        ``Psi = W^(-1/2) U``, hence ``Psi^T W Psi = I``. For vector outputs,
        the flattened row metric is also where characteristic unit scales
        belong. The default is the identity metric for backward compatibility.

        If ``return_tangents`` is true, returns ``(s, Psi, q)`` with OSTP
        parameter tangents ``q[:, k]`` satisfying
        ``J_f(Xq) q[:, k] = s[k] Psi[:, k]``. At arbitrary new points the
        continuous scaled modes are ``prediction_jacobian(Xnew) @ q`` and
        their analytic input derivatives are
        ``prediction_gradient_jacobian(Xnew) @ q``. Thus a second distilled
        network is optional rather than required for continuous modes.
        """
        if n_modes is not None:
            if isinstance(n_modes, bool):
                raise ValueError("n_modes must be a non-negative integer")
            try:
                n_modes = operator.index(n_modes)
            except TypeError as exc:
                raise ValueError("n_modes must be a non-negative integer") from exc
            if n_modes < 0:
                raise ValueError("n_modes must be a non-negative integer")
        Jf = self.prediction_jacobian(Xq)  # (B, P)
        cur = self.curvature
        Q = cur.parameter_factor(self.flavor)
        B = Jf @ Q

        if metric is None:
            weighted = B
            unweight = lambda U: U
        else:
            W = torch.as_tensor(metric, dtype=B.dtype, device=B.device)
            if not bool(torch.isfinite(W).all()):
                raise ValueError("metric entries must be finite")
            if W.ndim == 1:
                if W.numel() != B.shape[0]:
                    raise ValueError(
                        f"metric has {W.numel()} row weights; expected {B.shape[0]}"
                    )
                if not bool((W > 0.0).all()):
                    raise ValueError("diagonal metric weights must be strictly positive")
                root = W.sqrt()
                weighted = root.unsqueeze(1) * B
                unweight = lambda U: U / root.unsqueeze(1)
            elif W.ndim == 2:
                expected = (B.shape[0], B.shape[0])
                if tuple(W.shape) != expected:
                    raise ValueError(f"metric has shape {tuple(W.shape)}; expected {expected}")
                scale = max(1.0, float(W.abs().max()))
                atol = 100.0 * torch.finfo(W.dtype).eps * scale
                if not torch.allclose(W, W.T, rtol=0.0, atol=atol):
                    raise ValueError("dense metric must be symmetric")
                W = 0.5 * (W + W.T)
                try:
                    root = torch.linalg.cholesky(W).T
                except RuntimeError as exc:
                    raise ValueError("dense metric must be positive definite") from exc
                weighted = root @ B
                unweight = lambda U: torch.linalg.solve(root, U)
            else:
                raise ValueError("metric must be a row-weight vector or a dense matrix")

        U, S, Vh = torch.linalg.svd(weighted, full_matrices=False)
        if S.numel():
            numerical_tol = max(weighted.shape) * torch.finfo(S.dtype).eps * S[0]
            nonzero = S > numerical_tol
            U, S, Vh = U[:, nonzero], S[nonzero], Vh[nonzero]
        if n_modes is not None:
            U, S, Vh = U[:, :n_modes], S[:n_modes], Vh[:n_modes]
        Psi = unweight(U)
        if return_tangents:
            tangents = Q @ Vh.T
            return S, Psi, tangents
        return S, Psi

    def evaluate_tangent_modes(self, Xq: torch.Tensor, tangents: torch.Tensor,
                               *, input_gradient: bool = False) -> torch.Tensor:
        """Evaluate continuous scaled modes ``J_f q`` or ``J_grad(f) q``.

        ``tangents`` are the OSTP columns returned by
        :meth:`uncertainty_modes` with ``return_tangents=True``. The result is
        flattened over query/output (and input-gradient) rows, with one mode
        per column.
        """
        q = torch.as_tensor(
            tangents, dtype=self.theta_tsop_hat.dtype, device=self.theta_tsop_hat.device
        )
        if q.ndim != 2 or q.shape[0] != self.curvature.n_params:
            raise ValueError(
                f"tangents must have shape ({self.curvature.n_params}, K); "
                f"got {tuple(q.shape)}"
            )
        J = (self.prediction_gradient_jacobian(Xq) if input_gradient
             else self.prediction_jacobian(Xq))
        return J @ q
