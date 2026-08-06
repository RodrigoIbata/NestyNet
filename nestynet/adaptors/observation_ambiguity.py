# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Ambiguity diagnostics for windowed fits: what did the data determine?

A window with a hole does not make the reconstruction impossible; it makes
parts of it *prior-selected* rather than data-determined.  This module
quantifies that split for any observation-model provider, independently of
the segmented Gaussian evidence controller:

* ``observed_information``: the Gauss--Newton curvature ``H = J^T J`` of the
  observed (deviance) residuals -- the Fisher information at the optimum.
* ``effective_dimension``: MacKay's number of data-determined parameter
  combinations, ``d_obs = tr[H (H + P)^{-1}]`` relative to a prior precision
  ``P``, computed from the prior-whitened spectrum.
* ``ambiguity_modes``: the generalized eigenmodes of ``H`` relative to ``P``.
  Small eigenvalues are the window-null directions -- parameter combinations
  the observations barely constrain.
* ``latent_envelope``: the operational form of the diagnostic.  Perturb the
  parameters along the most ambiguous modes as far as a chosen observed
  deviance budget allows (capped at ``max_scale`` for genuinely null modes)
  and record how much the *latent field* moves at each node.  Wide envelope
  where the window has no support, narrow where it does: the reconstruction
  should be reported with this envelope, not as one dewindowed curve.

Conventions: ``H`` and the returned modes live in the provider's jvp (OSTP)
coordinate system; perturbations are mapped to parameter storage through the
provider's OSTP-to-storage gather.  Modes are normalized to unit prior
metric, ``v^T P v = 1``, so the whitened eigenvalue ``lam`` is the
data-to-prior information ratio and the quadratic deviance cost of a step
``t v`` is ``t^2 lam``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

__all__ = [
    "observed_information",
    "effective_dimension",
    "ambiguity_modes",
    "latent_envelope",
    "ambiguity_report",
]


# ---------------------------------------------------------------------------
# curvature and prior whitening
# ---------------------------------------------------------------------------

def observed_information(provider, cache: Optional[dict] = None) -> torch.Tensor:
    """Gauss--Newton curvature H = J^T J of the observed residuals (P, P).

    With deviance residuals this approaches the Fisher information at the
    optimum.  Columns are in the provider's jvp (OSTP) coordinates.
    """
    if cache is None:
        cache = provider.build_cache(None)
    J = provider.jacobian(cache)  # (rows, O, P)
    Jf = J.reshape(-1, int(provider.num_parameters()))
    return Jf.mT @ Jf


def _whiten_factors(prior_precision, p: int, *, device, dtype):
    """Return (whiten, unwhiten) maps for the prior metric.

    ``whiten(H) = W H W^T`` with ``W = P^{-1/2}`` (so eigenvalues are
    data-to-prior ratios) and ``unwhiten(v_hat) = W^T v_hat`` (so modes have
    unit prior metric).
    """
    P_t = torch.as_tensor(prior_precision, device=device, dtype=dtype)
    if P_t.ndim == 0:
        if float(P_t) <= 0.0:
            raise ValueError("prior_precision must be positive")
        s = 1.0 / torch.sqrt(P_t)

        def whiten(H):
            return H * (s * s)

        def unwhiten(v):
            return v * s

        return whiten, unwhiten
    if P_t.ndim == 1:
        if P_t.numel() != p:
            raise ValueError(f"diagonal prior_precision must have {p} entries")
        if float(P_t.min()) <= 0.0:
            raise ValueError("prior_precision must be positive")
        w = 1.0 / torch.sqrt(P_t)

        def whiten(H):
            return H * w.unsqueeze(0) * w.unsqueeze(1)

        def unwhiten(v):
            return v * w.reshape(-1, *([1] * (v.ndim - 1)))

        return whiten, unwhiten
    if P_t.ndim == 2:
        if P_t.shape != (p, p):
            raise ValueError(f"dense prior_precision must be ({p}, {p})")
        L = torch.linalg.cholesky(P_t)  # P = L L^T

        def whiten(H):
            tmp = torch.linalg.solve_triangular(L, H, upper=False)
            return torch.linalg.solve_triangular(L, tmp.mT, upper=False).mT

        def unwhiten(v):
            return torch.linalg.solve_triangular(L.mT, v, upper=True)

        return whiten, unwhiten
    raise ValueError("prior_precision must be a scalar, a diagonal, or a dense matrix")


def ambiguity_modes(
    provider,
    prior_precision,
    *,
    cache: Optional[dict] = None,
    H: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Generalized eigenmodes of the observed information relative to the prior.

    Solves ``H v = lam P v`` via the prior-whitened symmetric eigenproblem.
    Returns eigenvalues ascending (most ambiguous first), modes as columns of
    ``modes`` (jvp/OSTP coordinates, unit prior metric), the per-mode
    informedness ``lam/(1+lam)``, and ``d_obs = sum lam/(1+lam)``.
    """
    if H is None:
        H = observed_information(provider, cache)
    p = int(H.shape[0])
    whiten, unwhiten = _whiten_factors(prior_precision, p, device=H.device, dtype=H.dtype)
    H_hat = whiten(H)
    evals, evecs = torch.linalg.eigh(0.5 * (H_hat + H_hat.mT))
    evals = evals.clamp_min(0.0)
    modes = unwhiten(evecs)
    informedness = evals / (1.0 + evals)
    return {
        "eigenvalues": evals,
        "modes": modes,
        "informedness": informedness,
        "d_obs": float(informedness.sum()),
        "n_params": p,
    }


def effective_dimension(
    provider,
    prior_precision,
    *,
    cache: Optional[dict] = None,
    H: Optional[torch.Tensor] = None,
) -> float:
    """d_obs = tr[H (H + P)^{-1}]: data-determined parameter combinations."""
    return ambiguity_modes(provider, prior_precision, cache=cache, H=H)["d_obs"]


# ---------------------------------------------------------------------------
# the perturbation envelope
# ---------------------------------------------------------------------------

def _ostp_to_storage(provider, v: torch.Tensor) -> torch.Tensor:
    mapper = getattr(provider, "_provider_ostp_to_tsop", None)
    if callable(mapper):
        return torch.as_tensor(mapper(v)).reshape(-1)
    return v


@torch.no_grad()
def latent_envelope(
    provider,
    prior_precision,
    *,
    cache: Optional[dict] = None,
    n_modes: int = 5,
    deviance_budget: float = 1.0,
    max_scale: float = 10.0,
    nonlinearity_backtracks: int = 60,
) -> Dict[str, Any]:
    """Perturb along the most ambiguous modes and record the latent-field sweep.

    For each of the ``n_modes`` smallest generalized eigenmodes, step the
    parameters by ``+-t v`` with ``t`` chosen so the *observed* deviance
    increases by at most ``deviance_budget`` (quadratic estimate
    ``t = sqrt(budget/lam)``, verified against the true deviance and
    backtracked under nonlinearity), capped at ``max_scale``.  A mode capped
    at ``max_scale`` is flagged: the data do not constrain it at all, and the
    reported width there is set by the cap (equivalently, by the prior), not
    by the observations.

    Returns the per-node envelope half-width ``max_i,sign |f(theta +- t_i
    v_i) - f(theta)|`` of shape (Q, O), the per-mode scales and achieved
    deviance increases, and the mode report.  Parameters are restored on
    exit.

    Evaluate this at a *fitted* state: at a non-optimal point the deviance
    tolerance also admits large misfit-reducing excursions (the cross term
    ``<r, dr>`` can be negative) and the envelope loses its meaning as the
    data-equivalence band of the reconstruction.
    """
    if cache is None:
        cache = provider.build_cache(None)
    report = ambiguity_modes(provider, prior_precision, cache=cache)
    k = min(int(n_modes), int(report["n_params"]))

    params = [p for p in provider.parameters() if p.requires_grad]
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()
    f0 = cache["f_latent"]
    dev0 = float(provider.deviance(cache))

    env = torch.zeros_like(f0)
    scales, dev_increases, capped = [], [], []
    try:
        for i in range(k):
            lam = float(report["eigenvalues"][i])
            v = report["modes"][:, i]
            dv = _ostp_to_storage(provider, v)
            t_quad = (
                float(max_scale)
                if lam <= 0.0
                else min(float((deviance_budget / lam) ** 0.5), float(max_scale))
            )
            # "capped" records that the data did not set the scale (the
            # quadratic estimate ran into max_scale); the true-deviance
            # backtracking below still applies -- a linearly-null mode can be
            # nonlinearly visible (e.g. a steep hinge swinging into the
            # window), and the probe must respect the observed budget always
            is_capped = t_quad >= float(max_scale)
            t = float(t_quad)
            achieved = 0.0
            within_budget = False
            for _ in range(max(1, int(nonlinearity_backtracks))):
                worst = 0.0
                for sign in (1.0, -1.0):
                    torch.nn.utils.vector_to_parameters(theta0 + sign * t * dv, params)
                    worst = max(worst, float(provider.deviance()) - dev0)
                achieved = worst
                if worst <= 1.05 * float(deviance_budget):
                    within_budget = True
                    break
                t *= 0.7
            if not within_budget:
                # no admissible scale found (extreme nonlinearity): exclude the
                # mode rather than pollute the envelope with a probe that
                # violates the observed budget
                t, achieved = 0.0, 0.0
            if t > 0.0:
                for sign in (1.0, -1.0):
                    torch.nn.utils.vector_to_parameters(theta0 + sign * t * dv, params)
                    f_pert = provider.build_cache(None)["f_latent"]
                    env = torch.maximum(env, (f_pert - f0).abs())
            scales.append(t)
            dev_increases.append(achieved)
            capped.append(bool(is_capped))
    finally:
        torch.nn.utils.vector_to_parameters(theta0, params)

    return {
        "envelope": env,
        "mode_scales": torch.tensor(scales, dtype=f0.dtype),
        "deviance_increases": torch.tensor(dev_increases, dtype=f0.dtype),
        "capped": capped,
        "modes_report": report,
    }


def ambiguity_report(
    provider,
    prior_precision,
    *,
    cache: Optional[dict] = None,
    n_modes: int = 5,
    deviance_budget: float = 1.0,
    max_scale: float = 10.0,
) -> Dict[str, Any]:
    """Bundle: d_obs, mode spectrum, and the latent perturbation envelope."""
    if cache is None:
        cache = provider.build_cache(None)
    out = latent_envelope(
        provider,
        prior_precision,
        cache=cache,
        n_modes=n_modes,
        deviance_budget=deviance_budget,
        max_scale=max_scale,
    )
    report = out.pop("modes_report")
    return {**report, **out}
