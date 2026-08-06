# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Errors-in-variables (ODR) fitting: de-biases a model when the *inputs* carry
measurement error.

Unlike ordinary weighted least squares (which assumes ``x`` is exact) and unlike
the effective-variance reweighting of
:class:`~nestynet.adaptors.ErrorsInVariablesAdaptor` (which propagates the input
covariance into the residual weight but does **not** correct the input point),
this routine performs full orthogonal-distance regression:

    minimize over (theta, {delta_x_i})
        sum_i (y_i - f(x_i + delta_x_i, theta))^2 / sigma_y_i^2
             + delta_x_i^T Sigma_x_i^{-1} delta_x_i .

Each iteration takes a *joint* Gauss-Newton step in ``(theta, delta_x)`` evaluated
at the corrected inputs ``x + delta_x`` (the per-point input error ``delta_x_i`` is
Schur-eliminated), so -- unlike alternating minimisation, which stalls on the
bilinear coupling -- it converges to the de-biased ODR estimate.  Handles
heteroscedastic vector inputs: a per-point full covariance ``Sigma_x_i`` (with
correlations) is supported (the "Gaia-like correlation matrix" case).

The elimination itself lives in :mod:`nestynet.optimizer.elimination`, which
states the Schur contract once and supplies the per-datum block used here.  Two
solver routes share that contract: a dense reduced normal matrix, and a
matrix-free route that applies the reduced operator through the provider's
analytic JVP/VJP and never materialises anything of size ``P x P``.

``Sigma_x`` must be declared from outside the fit.  It is the only term that
stops the model from driving the residual to zero by sliding every observation
onto the curve, so estimating it from the residuals would collapse the method.

Scalar output only.  Best suited to parametric / moderate-parameter models (where
the input bias distorts meaningful parameters); for flexible neural surrogates the
de-biasing effect is small.  Ill-conditioned models should use ``warm_start=True``
(the default), which pre-fits ``theta`` ignoring x-error before refining.
"""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch

from nestynet.optimizer.config import LMConfig
from nestynet.optimizer.elimination import LatentInputBlock, ReducedOperator
from nestynet.optimizer.elimination.reduced import pcg_solve
from nestynet.optimizer.gauss_newton_ops import ResidualsModule


def build_input_covariance(sigma_x, x_cov, B, Nx, device, dtype):
    """Return the declared per-point input covariance ``Sigma_x`` as [B, Nx, Nx].

    Accepts either a diagonal ``sigma_x`` (scalar, per-dimension or per-point)
    or a full ``x_cov`` (shared or per-point).  Exactly one must be supplied.
    Public because the statistical layer needs the same normalisation when it
    builds an errors-in-variables sister from a converged fit.
    """
    if x_cov is not None:
        C = torch.as_tensor(x_cov, device=device, dtype=dtype)
        if C.dim() == 2:
            return C.expand(B, Nx, Nx).contiguous()
        return C
    if sigma_x is None:
        raise ValueError("provide sigma_x or x_cov")
    s = torch.as_tensor(sigma_x, device=device, dtype=dtype)
    if s.dim() == 0:
        var = (s * s).expand(B, Nx)
    elif s.dim() == 1:
        var = (s * s).expand(B, Nx)
    else:
        var = s * s                                   # [B, Nx]
    return torch.diag_embed(var)


# Backward-compatible internal alias.
_build_Sx = build_input_covariance


def _theta_jac(adapt, cache, P, dtype):
    """df/dtheta as [B, P] (scalar output)."""
    if hasattr(adapt, "jacobian"):
        try:
            return (-adapt.jacobian(cache))[:, 0, :]
        except Exception:
            pass
    eye = torch.eye(P, dtype=dtype)
    return torch.stack([(-adapt.jvp(cache, eye[p])).reshape(-1) for p in range(P)], dim=1)


def _theta_jvp(adapt, cache, v, B):
    """Return ``(df/dtheta) v`` as [B] using the provider's analytic JVP."""
    return (-adapt.jvp(cache, v)).reshape(B)


def _theta_vjp(adapt, cache, w):
    """Return ``(df/dtheta)^T w`` as [P] using the provider's analytic VJP."""
    return (-adapt.vjp(cache, w.reshape(-1, 1))).reshape(-1)


def _flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _set_flat(model, v):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel(); p.copy_(v[i:i + n].reshape(p.shape)); i += n


def _warm_start(model, adapt_ctor, x, y, sy, device, epochs):
    from nestynet.optimizer.predictive_lm.main import Predictive_LM_Optimizer
    base = adapt_ctor(model)
    rm = lambda _o: ResidualsModule([base], [(x, y, sy)], device, can_cache=True)
    cfg = LMConfig(verbose=False, chisq_tol=1e-14)
    lm = Predictive_LM_Optimizer(list(model.parameters()), [rm], cfg=cfg)
    for _ in range(epochs):
        lm.step()
        if lm.state.get("halt"):
            break


def _resolve_solver(linear_solver, n_params, dense_threshold):
    """Return 'dense' or 'matrix_free', resolving the 'auto' policy."""
    name = str(linear_solver).strip().lower()
    if name == "auto":
        return "dense" if int(n_params) <= int(dense_threshold) else "matrix_free"
    if name not in {"dense", "matrix_free"}:
        raise ValueError(
            f"linear_solver must be 'auto', 'dense' or 'matrix_free'; got {linear_solver!r}"
        )
    return name


def fit_errors_in_variables(
    model, adapt_ctor, x, y, *, sigma_y, sigma_x=None, x_cov=None,
    n_iter=60, warm_start=True, warm_epochs=80, lam0=1.0, tol=1e-13, verbose=False,
    linear_solver="dense", dense_threshold=4096, pcg_rtol=1e-8, pcg_maxiter=None,
    diag_probes=16, solver_seed=12345,
):
    """Fit ``model`` to (x, y) accounting for input errors (full ODR). In-place.

    Parameters
    ----------
    model : torch.nn.Module           the (scalar-output) model, fit in place.
    adapt_ctor : callable             ``adapt_ctor(model) -> LAProvider`` (e.g.
                                      ``lambda m: SegmentedAdaptor(m, ...)``).
    x, y : Tensor                     observed inputs [B, Nx] and targets [B, 1].
    sigma_y : scalar | [B] | [B,1]    output std (heteroscedastic allowed).
    sigma_x : scalar | [Nx] | [B,Nx]  diagonal input std, OR
    x_cov   : [Nx,Nx] | [B,Nx,Nx]     full (per-point) input covariance.
    warm_start : bool                 pre-fit theta ignoring x-error (recommended
                                      for ill-conditioned models).
    linear_solver : str               ``'dense'`` (default) forms the reduced
                                      normal matrix; ``'matrix_free'`` applies it
                                      through the provider JVP/VJP with PCG;
                                      ``'auto'`` picks by parameter count.
    dense_threshold : int             parameter count above which ``'auto'``
                                      selects the matrix-free route.
    pcg_rtol, pcg_maxiter             matrix-free inner solve controls.
    diag_probes, solver_seed          Hutchinson probes and seed for the
                                      matrix-free damping metric.

    Returns
    -------
    dict with ``delta_x`` [B,Nx] (fitted input corrections), ``objective`` history,
    ``n_iter``, ``converged``, ``linear_solver`` and ``solver_history``.

    Notes
    -----
    The default remains the dense route, so behaviour is unchanged for existing
    callers.  The matrix-free route is opt-in because its damping metric is a
    stochastic diagonal estimate rather than the exact diagonal, which changes
    the Levenberg-Marquardt path (though not the stationary point it seeks).
    """
    x = torch.as_tensor(x); y = torch.as_tensor(y)
    B, Nx = x.shape
    device, dtype = x.device, x.dtype
    sy = torch.as_tensor(sigma_y, device=device, dtype=dtype)
    sy2 = (sy * sy).reshape(-1).expand(B).contiguous() if sy.numel() in (1, B) else (sy * sy).reshape(B)
    y_col = y.reshape(B, 1)
    sy_col = torch.sqrt(sy2).reshape(B, 1)
    Sx = _build_Sx(sigma_x, x_cov, B, Nx, device, dtype)
    P = sum(p.numel() for p in model.parameters())
    solver_name = _resolve_solver(linear_solver, P, dense_threshold)

    # Sigma_x^{-1} is built inside LatentInputBlock, which floors the covariance
    # so that an exactly zero input variance means "this point is pinned" rather
    # than a singular prior.
    Sx_inv = torch.linalg.inv(
        Sx + max(1e-30, 1e-12 * float(Sx.diagonal(dim1=-2, dim2=-1).clamp(min=0).mean()))
        * torch.eye(Nx, device=device, dtype=dtype)
    )

    if warm_start:
        _warm_start(model, adapt_ctor, x, y_col, sy_col, device, warm_epochs)

    dx = torch.zeros(B, Nx, device=device, dtype=dtype)
    lam = float(lam0)

    def objective(theta_vec, dxv):
        _set_flat(model, theta_vec)
        with torch.no_grad():
            f = model(x + dxv).reshape(B)
        ry = ((y.reshape(B) - f) ** 2 / sy2).sum()
        rx = torch.einsum("bi,bij,bj->b", dxv, Sx_inv, dxv).sum()
        return float((ry + rx).detach())

    obj = objective(_flat(model), dx)
    hist = [obj]; converged = False; solver_history = []
    weights = 1.0 / sy2

    for it in range(n_iter):
        adapt = adapt_ctor(model)
        cache = adapt.build_cache((x + dx, y_col, sy_col))
        f = cache["f"].reshape(B)
        r0 = y.reshape(B) - f
        Jx = adapt.grad(cache)[:, 0, :]                          # [B, Nx]

        block = LatentInputBlock(grad_x=Jx, weights=weights, x_cov=Sx, delta_x=dx)

        if solver_name == "dense":
            Jth = _theta_jac(adapt, cache, P, dtype)             # [B, P]
            op = ReducedOperator(
                block=block,
                jvp=lambda v: Jth @ v,
                vjp=lambda w: Jth.transpose(0, 1) @ w,
                n_params=P,
                dense_jacobian=Jth,
            )
            A = op.dense()
            A_diag = torch.diag(A).clamp(min=1e-30)
        else:
            op = ReducedOperator(
                block=block,
                jvp=lambda v: _theta_jvp(adapt, cache, v, B),
                vjp=lambda w: _theta_vjp(adapt, cache, w),
                n_params=P,
                diag_probes=diag_probes,
                diag_seed=int(solver_seed) + it,
            )
            A_diag = op.diag()

        g = op.reduced_rhs(r0)
        theta0 = _flat(model)
        accepted = False
        solve_info: dict[str, Any] = {"solver": solver_name, "converged": False, "iterations": 0}

        for _try in range(40):
            if solver_name == "dense":
                Ad = A + lam * torch.diag(A_diag)
                try:
                    h = torch.linalg.solve(Ad, g)
                except Exception:
                    lam *= 10; continue
                solve_info = {"solver": "dense", "converged": True, "iterations": 1}
            else:
                h, solve_info = pcg_solve(
                    lambda v: op.matvec(v) + lam * A_diag * v,
                    g,
                    diag=(1.0 + lam) * A_diag,
                    rtol=pcg_rtol,
                    maxiter=pcg_maxiter,
                )
                solve_info["solver"] = "matrix_free_schur_pcg"
                if not solve_info["converged"]:
                    lam *= 4; continue

            Ddx = op.recover_block_step(r0, h)
            new_obj = objective(theta0 + h, dx + Ddx)
            if new_obj < obj - 1e-15 * abs(obj):
                dx = dx + Ddx; obj = new_obj
                lam = max(lam * 0.5, 1e-12); accepted = True; break
            _set_flat(model, theta0); lam *= 4

        solver_history.append(dict(solve_info))
        hist.append(obj)
        if verbose and it % 10 == 0:
            print(f"[odr] it={it} obj={obj:.6e} lam={lam:.1e}")
        if not accepted or abs(hist[-2] - hist[-1]) < tol * max(1.0, abs(hist[-1])):
            converged = True; break

    return dict(delta_x=dx, objective=hist, n_iter=len(hist) - 1, converged=converged,
                linear_solver=solver_name, solver_history=solver_history)


@dataclass
class EIVBootstrapResult:
    """Coherent joint (x, y) measurement bootstrap output.

    Every draw is internally consistent: the perturbed inputs, the refitted
    parameters, the fitted latent corrections and the predictions of draw ``b``
    all belong to the same realisation and must not be mixed across draws.

    These are *measurement repetitions*, not additional independent
    observations.  Averaging them within an experimental unit is meaningful;
    treating them as extra units is not.
    """

    parameter_draws: torch.Tensor        # [n_draws, P]
    delta_x_draws: torch.Tensor          # [n_draws, B, Nx]
    latent_x_draws: torch.Tensor         # [n_draws, B, Nx]
    prediction_draws: torch.Tensor       # [n_draws, B, 1]
    converged: torch.Tensor              # [n_draws] bool
    metadata: dict = field(default_factory=dict)

    @property
    def n_draws(self) -> int:
        return int(self.parameter_draws.shape[0])

    @property
    def n_converged(self) -> int:
        return int(self.converged.sum())


def bootstrap_errors_in_variables(
    model, adapt_ctor, x, y, *, sigma_y, sigma_x=None, x_cov=None,
    n_draws=32, seed=12345, fit_kwargs=None,
):
    """Parametric bootstrap keeping each ``(x, y, theta, delta_x)`` draw coherent.

    Each draw perturbs the measured inputs and targets from their declared joint
    Gaussian measurement model, refits a private copy of the model with the
    latent-input Schur solver, and returns the parameters, latent corrections,
    corrected inputs and predictions belonging to that same realisation.

    The declared measurement model is an input to this routine, never estimated
    from the data.  Draws may subsequently be propagated through derivative
    jets, symbolic candidate refits and rollout evaluation, provided the same
    draw index is carried through the whole chain.

    Parameters
    ----------
    n_draws : int      number of measurement realisations.
    seed : int         generator seed, so a bundle is reproducible.
    fit_kwargs : dict  extra keyword arguments forwarded to
                       :func:`fit_errors_in_variables` (for example
                       ``{"linear_solver": "matrix_free"}``).
    """
    x = torch.as_tensor(x)
    y = torch.as_tensor(y).reshape(x.shape[0], -1)
    B, Nx = x.shape
    device, dtype = x.device, x.dtype

    sy = torch.as_tensor(sigma_y, device=device, dtype=dtype)
    sy = sy.expand_as(y) if sy.numel() == 1 else sy.reshape_as(y)
    Sx = _build_Sx(sigma_x, x_cov, B, Nx, device, dtype)

    eye = torch.eye(Nx, device=device, dtype=dtype)
    chol_x = torch.linalg.cholesky(Sx + torch.finfo(dtype).eps * eye)

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    kwargs = dict(fit_kwargs or {})

    parameters, deltas, latents, predictions, converged = [], [], [], [], []
    for _ in range(int(n_draws)):
        noise_x = torch.randn(B, Nx, generator=generator, device=device, dtype=dtype)
        noise_y = torch.randn(*y.shape, generator=generator, device=device, dtype=dtype)
        x_draw = x + torch.einsum("bij,bj->bi", chol_x, noise_x)
        y_draw = y + sy * noise_y

        draw_model = deepcopy(model)
        out = fit_errors_in_variables(
            draw_model, adapt_ctor, x_draw, y_draw,
            sigma_y=sy, sigma_x=sigma_x, x_cov=x_cov, **kwargs,
        )
        latent = x_draw + out["delta_x"]
        with torch.no_grad():
            prediction = draw_model(latent).reshape_as(y)

        parameters.append(_flat(draw_model))
        deltas.append(out["delta_x"])
        latents.append(latent)
        predictions.append(prediction)
        converged.append(bool(out["converged"]))

    return EIVBootstrapResult(
        parameter_draws=torch.stack(parameters),
        delta_x_draws=torch.stack(deltas),
        latent_x_draws=torch.stack(latents),
        prediction_draws=torch.stack(predictions),
        converged=torch.as_tensor(converged, device=device, dtype=torch.bool),
        metadata={
            "n_draws": int(n_draws),
            "seed": int(seed),
            "joint_xy_measurement_bootstrap": True,
            "schur_latent_input_refit": True,
            "draws_are_measurement_repetitions": True,
        },
    )
