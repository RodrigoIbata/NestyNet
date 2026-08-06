# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
L-BFGS escape hatch mixin for the Predictive LM optimizer.

When the LM optimizer stalls (consecutive step rejections with rising lambda),
a short burst of L-BFGS iterations is run using the existing analytic J^T r
gradient infrastructure.  No autograd is required.

L-BFGS can navigate degenerate directions (e.g., multiplicative gauge freedoms
in ``y = P * NN()`` or ``y = NN1() * NN2()``) that cause the LM trust region
to collapse.  After L-BFGS makes progress, control returns to LM with a reset
lambda for superquadratic convergence near the new basin.

Additionally, a *warm* one-shot L-BFGS probe is available.  It maintains a ring
buffer of ``(s, y)`` curvature pairs harvested from accepted LM steps (essentially
free since ``J^T r`` and the accepted step are already computed).  On every lambda
increase (rejection), a single trust-region-clipped L-BFGS step is tried before
resorting to the full interlude.  When LM always accepts, this adds zero cost
beyond storing ``m`` vector pairs.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor


def _real_ip(a: Tensor, b: Tensor) -> float:
    """Real inner product used for real-valued objectives (supports complex tensors)."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    if a.is_complex() or b.is_complex():
        return float(torch.vdot(a, b).real)
    return float(a.dot(b))


class LBFGSEscapeMixin:
    """Mixin that adds an L-BFGS escape hatch to :class:`Predictive_LM_Optimizer`."""

    def _lbfgs_warm_secant_gate_ready(self, *, lam_increased: bool, n_rej: int) -> bool:
        state = self.state
        if not bool(getattr(self, "lbfgs_warm_secant_gate_enable", False)):
            state["lbfgs_warm_secant_gate_last_ready"] = True
            state["lbfgs_warm_secant_gate_last_reason"] = "disabled"
            return True
        if not lam_increased:
            state["lbfgs_warm_secant_gate_last_ready"] = False
            state["lbfgs_warm_secant_gate_last_reason"] = "no_lam_increase"
            return False

        stable_accepts = int(state.get("secant_accept_count_since_reset", 0) or 0)
        min_stable = max(1, int(getattr(self, "lbfgs_warm_secant_min_stable_accepts", 3) or 3))
        if stable_accepts < min_stable:
            state["lbfgs_warm_secant_gate_last_ready"] = False
            state["lbfgs_warm_secant_gate_last_reason"] = "unstable_active_set"
            return False

        secant_summary = self._secant_diag_recent_summary()
        mismatch_pairs = int(secant_summary.get("pair_count", 0) or 0)
        min_pairs = max(1, int(getattr(self, "lbfgs_warm_secant_min_pairs", 3) or 3))
        if mismatch_pairs < min_pairs:
            state["lbfgs_warm_secant_gate_last_ready"] = False
            state["lbfgs_warm_secant_gate_last_reason"] = "insufficient_secant_history"
            return False

        med_mismatch = secant_summary.get("median_mismatch", None)
        med_cosine = secant_summary.get("median_cosine", None)
        med_curv_mismatch = secant_summary.get("median_dir_curv_mismatch", None)

        state["lbfgs_warm_secant_median_mismatch"] = med_mismatch
        state["lbfgs_warm_secant_median_cosine"] = med_cosine
        state["lbfgs_warm_secant_median_dir_curv_mismatch"] = med_curv_mismatch

        mismatch_thresh = float(getattr(self, "lbfgs_warm_secant_mismatch_thresh", 0.25))
        if med_mismatch is None or med_mismatch < mismatch_thresh:
            state["lbfgs_warm_secant_gate_last_ready"] = False
            state["lbfgs_warm_secant_gate_last_reason"] = "mismatch_too_small"
            return False

        cosine_max = float(getattr(self, "lbfgs_warm_secant_cosine_max", 0.95))
        curv_thresh = float(getattr(self, "lbfgs_warm_secant_dir_curv_mismatch_thresh", 0.5))
        poor_alignment = False
        if med_cosine is not None and med_cosine <= cosine_max:
            poor_alignment = True
        if med_curv_mismatch is not None and med_curv_mismatch >= curv_thresh:
            poor_alignment = True
        if not poor_alignment:
            state["lbfgs_warm_secant_gate_last_ready"] = False
            state["lbfgs_warm_secant_gate_last_reason"] = "alignment_not_poor"
            return False

        weak_rho = False
        rho_last = state.get("last_rho", None)
        try:
            rho_val = float(rho_last)
            weak_rho = math.isfinite(rho_val) and (rho_val <= float(getattr(self, "lbfgs_warm_secant_rho_max", 0.25)))
        except Exception:
            weak_rho = False
        reject_gate = max(1, int(getattr(self, "lbfgs_warm_secant_reject_gate", 2) or 2))
        if not (n_rej >= reject_gate or weak_rho):
            state["lbfgs_warm_secant_gate_last_ready"] = False
            state["lbfgs_warm_secant_gate_last_reason"] = "lm_not_unhappy_enough"
            return False

        state["lbfgs_warm_secant_gate_last_ready"] = True
        state["lbfgs_warm_secant_gate_last_reason"] = "ready"
        return True

    # ------------------------------------------------------------------
    # Public entry point (called from core.py trigger)
    # ------------------------------------------------------------------
    def _lbfgs_interlude(
        self, p: Tensor, f_sq: Tensor,
    ) -> Tuple[bool, Tensor, Tensor]:
        """
        Run a short burst of L-BFGS when LM is stuck.

        Uses the existing analytic ``J^T r`` pathway for gradients — no autograd
        is required.  A simple backtracking (Armijo) line search guards each step.

        Parameters
        ----------
        p : Tensor
            Current flat parameter vector.
        f_sq : Tensor
            Current loss value (as returned by ``accum_f_sq``).

        Returns
        -------
        improved : bool
            Whether the objective was reduced.
        p_best : Tensor
            Best parameter vector found (unchanged if *improved* is ``False``).
        f_best : Tensor
            Loss at *p_best*.
        """
        max_iter: int = int(getattr(self, "lbfgs_escape_max_iter", 20))
        memory: int = int(getattr(self, "lbfgs_escape_memory", 10))
        vtiny: float = float(getattr(self, "vtiny", 1e-16))

        self.logger.debug(
            "[LM] L-BFGS escape: attempting %d iterations (memory=%d)",
            max_iter, memory,
        )

        max_batches = self._lbfgs_eval_max_batches()

        p_best = p.clone()
        p_cur = p.clone()
        if max_batches is None:
            f_cur = f_sq.clone()
        else:
            f_cur = self.accum_f_sq(self.residual_modules, p_cur, max_batches=max_batches)
        f_best = f_cur.clone()

        # L-BFGS history buffers
        S: list[Tensor] = []       # s_k = p_{k+1} - p_k
        Y: list[Tensor] = []       # y_k = g_{k+1} - g_k
        rho: list[float] = []      # 1 / (y_k . s_k)

        # Initial gradient:  g = J^T r = nabla phi
        g_cur = self._lbfgs_eval_gradient(p_cur, max_batches=max_batches)
        g_norm0 = float(g_cur.norm())
        if g_norm0 < vtiny:
            self.logger.debug("[L-BFGS escape] gradient near zero; aborting.")
            return False, p, f_sq
        grad_rel_tol = max(1e-8, vtiny ** 0.5)

        n_iter = 0
        for k in range(max_iter):
            n_iter = k + 1

            # --- L-BFGS two-loop recursion -> descent direction ---
            d = _lbfgs_two_loop(g_cur, S, Y, rho)

            # Verify descent
            dphi0 = _real_ip(g_cur, d)
            if dphi0 >= 0:
                self.logger.debug(
                    "[L-BFGS escape] iter %d: non-descent direction, resetting history", k,
                )
                S.clear(); Y.clear(); rho.clear()
                d = -g_cur
                dphi0 = _real_ip(g_cur, d)
                if dphi0 >= 0:
                    break  # gradient is essentially zero

            # --- Backtracking Armijo line search ---
            step, p_try, f_try = self._lbfgs_line_search(
                p_cur, f_cur, d, g0=g_cur, max_batches=max_batches,
            )
            if step <= 0:
                self.logger.debug("[L-BFGS escape] line search failed at iter %d", k)
                break

            # Gradient at the accepted point
            g_new = self._lbfgs_eval_gradient(p_try, max_batches=max_batches)

            # Update L-BFGS history
            s_k = p_try - p_cur
            y_k = g_new - g_cur
            sy = _real_ip(s_k, y_k)
            if sy > vtiny:
                if len(S) >= memory:
                    S.pop(0); Y.pop(0); rho.pop(0)
                S.append(s_k)
                Y.append(y_k)
                rho.append(1.0 / sy)

            p_cur = p_try
            g_cur = g_new
            f_cur = f_try

            if float(f_try) < float(f_best):
                p_best = p_try.clone()
                f_best = f_try.clone()

            self.logger.debug(
                "[L-BFGS escape] iter %d: loss=%.6e  best=%.6e  step=%.4g",
                k, float(f_try), float(f_best), step,
            )

            # Convergence (gradient vanished relative to starting norm)
            if float(g_new.norm()) <= grad_rel_tol * max(1.0, g_norm0):
                self.logger.debug("[L-BFGS escape] gradient converged at iter %d", k)
                break

        # --- evaluate outcome ---
        f_best_report = f_best
        if max_batches is not None:
            # Search was done at reduced fidelity; confirm against full objective
            # before handing control back to LM.
            f_best_report = self.accum_f_sq(self.residual_modules, p_best, max_batches=None)

        improved = float(f_best_report) < float(f_sq) * (1.0 - vtiny)
        if improved:
            self.logger.debug(
                "[L-BFGS escape] success: %.6e -> %.6e  (%.2f%% reduction, %d iters)",
                float(f_sq), float(f_best_report),
                100.0 * (1.0 - float(f_best_report) / max(float(f_sq), vtiny)),
                n_iter,
            )
            # Sync winning parameters into the model
            self._sync_eval_params(self.residual_modules, p_best)
        else:
            self.logger.debug(
                "[L-BFGS escape] no improvement (%.6e -> %.6e, %d iters)",
                float(f_sq), float(f_best_report), n_iter,
            )
            # Restore original parameters
            self._sync_eval_params(self.residual_modules, p)

        return improved, p_best, f_best_report

    # ------------------------------------------------------------------
    # Warm one-shot L-BFGS probe
    # ------------------------------------------------------------------
    def _lbfgs_warm_buffer(self) -> dict:
        """Lazily create and return the warm L-BFGS ring buffer in ``self.state``."""
        buf = self.state.get("_lbfgs_warm_buf", None)
        if buf is None:
            buf = {"S": [], "Y": [], "rho": []}
            self.state["_lbfgs_warm_buf"] = buf
        return buf

    def _lbfgs_warm_push(self, s: Tensor, y: Tensor) -> bool:
        """Push an ``(s, y)`` curvature pair into the warm ring buffer.

        The pair is accepted only when ``s^T y >= eps * ||s|| * ||y||``
        (positive curvature guard).  Returns ``True`` if stored.
        """
        eps = float(getattr(self, "lbfgs_warm_curvature_eps", 1e-8))
        memory = int(getattr(self, "lbfgs_warm_memory", 10))
        vtiny = float(getattr(self, "vtiny", 1e-16))

        sy = _real_ip(s, y)
        s_norm = float(s.norm())
        y_norm = float(y.norm())
        # Robustly reject degenerate/non-finite curvature pairs before rho=1/sy.
        if not math.isfinite(sy):
            return False
        if not math.isfinite(s_norm) or not math.isfinite(y_norm):
            return False
        if sy <= 0.0 or s_norm <= 0.0 or y_norm <= 0.0:
            return False
        curv_floor = max(eps * s_norm * y_norm, vtiny)
        if sy <= curv_floor:
            return False

        buf = self._lbfgs_warm_buffer()
        if len(buf["S"]) >= memory:
            buf["S"].pop(0)
            buf["Y"].pop(0)
            buf["rho"].pop(0)
        buf["S"].append(s.detach().clone())
        buf["Y"].append(y.detach().clone())
        buf["rho"].append(1.0 / sy)
        return True

    def _lbfgs_warm_clear(self) -> None:
        """Empty the warm ring buffer and remove stashed gradient / step."""
        buf = self.state.get("_lbfgs_warm_buf", None)
        if buf is not None:
            buf["S"].clear()
            buf["Y"].clear()
            buf["rho"].clear()
        self.state.pop("_lbfgs_warm_g_prev", None)
        self.state.pop("_lbfgs_warm_s_prev", None)

    def _lbfgs_warm_probe(
        self,
        p: Tensor,
        f_sq: Tensor,
        h_lm_norm: float,
    ) -> Tuple[bool, Tensor, Tensor, "float | None"]:
        """Try a single warm L-BFGS step clipped to the LM trust radius.

        Parameters
        ----------
        p : Tensor
            Current flat parameter vector.
        f_sq : Tensor
            Current loss (sum-of-squares).
        h_lm_norm : float
            Norm of the rejected LM step (in scaled coordinates if scaling is
            active), used as the trust-region radius for clipping.

        Returns
        -------
        accepted : bool
        p_new : Tensor
        f_new : Tensor
        rho : float | None
            Gain ratio for lambda update (None on failure).
        """
        vtiny = float(getattr(self, "vtiny", 1e-16))
        buf = self._lbfgs_warm_buffer()
        if len(buf["S"]) == 0:
            return False, p, f_sq, None

        # 1. Gradient (already computed by the LM loop)
        g = self.state.get("last_g_pure", None)
        if g is None or g.numel() != p.numel():
            return False, p, f_sq, None
        g = self._lbfgs_project_gradient(g)

        # 2. Two-loop recursion -> descent direction
        d = _lbfgs_two_loop(g, buf["S"], buf["Y"], buf["rho"])

        # 3. Verify descent
        gd = _real_ip(g, d)
        if gd >= 0:
            return False, p, f_sq, None

        # 4. Clip to trust radius (use parameter scaling if available)
        S_diag = self.state.get("_last_S_diag", None)
        if S_diag is not None and S_diag.numel() == d.numel():
            d_scaled_norm = float(torch.linalg.norm(d / S_diag))
        else:
            d_scaled_norm = float(torch.linalg.norm(d))
        if d_scaled_norm > vtiny and h_lm_norm > vtiny:
            clip = min(1.0, h_lm_norm / d_scaled_norm)
            if clip < 1.0:
                d = d * clip

        # 5. Project constraints
        p_try = self._lbfgs_project_candidate(p + d)

        # 6. Evaluate — the ONE extra function eval
        f_try = self.accum_f_sq(self.residual_modules, p_try)

        # 7. Check improvement
        if not (torch.isfinite(f_try).item() and float(f_try) < float(f_sq)):
            # Restore original parameters
            self._sync_eval_params(self.residual_modules, p)
            return False, p, f_sq, None

        # 8. Compute gain ratio via JᵀJ operator (pattern from _try_dogleg)
        rho_val: float | None = None
        from nestynet.optimizer.gauss_newton_ops import SumJTJ
        from nestynet.utils.dtype_utils import real_scalar
        A_ops = getattr(self, "_A_ops_global", None)
        if A_ops:
            try:
                Bglob = SumJTJ(A_ops)
                h = p_try - p
                JTJ_h = Bglob.matvec(h)
                phi0 = 0.5 * real_scalar(f_sq)
                phi1 = 0.5 * real_scalar(f_try)
                gh = _real_ip(g, h)
                pred = -gh - 0.5 * _real_ip(h, JTJ_h)
                if pred > vtiny:
                    rho_val = (phi0 - phi1) / pred
            except Exception:
                rho_val = None

        # Sync winning parameters into the model
        self._sync_eval_params(self.residual_modules, p_try)
        self.logger.debug(
            "[LM] warm L-BFGS probe: %.6e -> %.6e (rho=%.3g)",
            float(f_sq), float(f_try),
            rho_val if rho_val is not None else float("nan"),
        )
        return True, p_try, f_try, rho_val

    # ------------------------------------------------------------------
    # Helpers (full interlude)
    # ------------------------------------------------------------------
    def _lbfgs_eval_max_batches(self) -> int | None:
        """Evaluation fidelity used inside the L-BFGS escape."""
        n = getattr(self, "subsample_batches", None)
        if n is None:
            return None
        n_int = int(n)
        return n_int if n_int > 0 else None

    def _lbfgs_project_candidate(self, p_vec: Tensor) -> Tensor:
        """Project candidate parameters onto currently active linear/box constraints."""
        cons = getattr(self, "constraints", None)
        if cons is None or (not getattr(cons, "has_any", lambda: False)()):
            return p_vec

        p_proj = p_vec
        vtiny = float(getattr(self, "vtiny", 1e-16))
        tol = float(getattr(cons, "tol", 1e-8))
        max_active = max(1, int(getattr(cons, "max_active_set_iters", 3)))
        method = str(getattr(cons, "method", "range_space")).strip().lower()
        lower = getattr(cons, "lower", None)
        upper = getattr(cons, "upper", None)
        A_eq = getattr(cons, "A_eq", None)
        b_eq = getattr(cons, "b_eq", None)
        C_ineq = getattr(cons, "C_ineq", None)
        d_ineq = getattr(cons, "d_ineq", None)

        if p_vec.is_complex():
            if isinstance(lower, torch.Tensor) or isinstance(upper, torch.Tensor):
                raise TypeError(
                    "Box constraints require real-valued parameters; "
                    "complex numbers have no compatible ordering."
                )
            if (
                isinstance(C_ineq, torch.Tensor)
                and isinstance(d_ineq, torch.Tensor)
                and C_ineq.numel() > 0
            ):
                raise TypeError(
                    "Inequality constraints require real-valued parameters; "
                    "complex numbers have no compatible ordering."
                )

        def _apply_box(x: Tensor) -> Tensor:
            out = x
            if isinstance(lower, torch.Tensor):
                out = torch.max(out, lower)
            if isinstance(upper, torch.Tensor):
                out = torch.min(out, upper)
            return out

        p_proj = _apply_box(p_proj)

        for _ in range(max_active):
            # Equality projection: p <- p + A^H (A A^H)^(-1) (b - A p)
            if (
                method != "penalty"
                and isinstance(A_eq, torch.Tensor)
                and isinstance(b_eq, torch.Tensor)
                and A_eq.numel() > 0
            ):
                r_eq = b_eq - (A_eq @ p_proj)
                if float(r_eq.abs().max()) > tol:
                    AAH = A_eq @ A_eq.conj().transpose(-2, -1)
                    m = int(AAH.shape[0])
                    eye = torch.eye(m, dtype=AAH.dtype, device=AAH.device)
                    ridge = max(vtiny, tol) * eye
                    try:
                        lam = torch.linalg.solve(AAH + ridge, r_eq)
                    except RuntimeError:
                        lam = torch.linalg.lstsq(AAH + ridge, r_eq.unsqueeze(-1)).solution.squeeze(-1)
                    p_proj = p_proj + A_eq.conj().transpose(-2, -1) @ lam
                    p_proj = _apply_box(p_proj)

            # Add-only half-space projection for violated linear inequalities.
            if (
                isinstance(C_ineq, torch.Tensor)
                and isinstance(d_ineq, torch.Tensor)
                and C_ineq.numel() > 0
            ):
                viol = (C_ineq @ p_proj) - d_ineq
                viol_r = viol.real if viol.is_complex() else viol
                vmax, idx = torch.max(viol_r, dim=0)
                vmax_f = float(vmax)
                if vmax_f <= tol:
                    break
                c_row = C_ineq[int(idx)]
                denom = max(_real_ip(c_row, c_row), vtiny)
                p_proj = p_proj - (vmax_f / denom) * c_row
                p_proj = _apply_box(p_proj)
            else:
                break

        return p_proj

    def _lbfgs_eval_gradient(self, p_vec: Tensor, *, max_batches: int | None = None) -> Tensor:
        """Return nabla phi = J^T r at *p_vec*, optionally projected onto the
        tangent space of hard equality constraints (parameter ties).

        For hard equalities A_eq p = b_eq, L-BFGS should operate in the feasible
        subspace (null(A_eq)). Projecting the gradient keeps curvature pairs
        and search directions from accumulating components that will be removed
        by the candidate projection step.
        """
        self._sync_eval_params(self.residual_modules, p_vec)
        g = self._accum_gradient(self.residual_modules, p_vec, max_batches=max_batches)
        return self._lbfgs_project_gradient(g)

    def _lbfgs_project_gradient(self, g: Tensor) -> Tensor:
        """Project *g* onto null(A_eq):  g <- (I - A^H (A A^H)^{-1} A) g.

        No-op if there are no (hard) equality constraints.
        """
        cons = getattr(self, "constraints", None)
        if cons is None or not getattr(cons, "has_eq", lambda: False)():
            return g
        method = str(getattr(cons, "method", "range_space")).strip().lower()
        if method == "penalty":
            return g

        A = getattr(cons, "A_eq", None)
        if not isinstance(A, torch.Tensor) or A.numel() == 0:
            return g

        vtiny = float(getattr(self, "vtiny", 1e-16))
        tol = float(getattr(cons, "tol", 1e-8))

        Ag = A @ g                                  # (m,)
        AAH = A @ A.conj().transpose(-2, -1)         # (m,m)
        m = int(AAH.shape[0])
        eye = torch.eye(m, dtype=AAH.dtype, device=AAH.device)
        ridge = max(vtiny, tol) * eye
        try:
            lam = torch.linalg.solve(AAH + ridge, Ag)
        except RuntimeError:
            lam = torch.linalg.lstsq(AAH + ridge, Ag.unsqueeze(-1)).solution.squeeze(-1)
        return g - A.conj().transpose(-2, -1) @ lam

    def _lbfgs_line_search(
        self,
        p: Tensor,
        f: Tensor,
        d: Tensor,
        *,
        g0: Tensor,
        max_batches: int | None,
        c1: float = 1e-4,
        max_tries: int = 40,
        shrink: float = 0.5,
    ) -> Tuple[float, Tensor, Tensor]:
        """Backtracking Armijo line search.  Returns ``(step, p_new, f_new)``.

        *step* is zero on failure (caller should abort).
        """
        phi0 = 0.5 * float(f)
        step = 1.0
        vtiny = float(getattr(self, "vtiny", 1e-16))

        for _ in range(max_tries):
            p_try = self._lbfgs_project_candidate(p + step * d)
            s = p_try - p

            if float(s.norm()) <= vtiny:
                step *= shrink
                continue

            # With projection, use the actual displacement in the Armijo model.
            dphi_proj = _real_ip(g0, s)
            if dphi_proj >= -vtiny:
                step *= shrink
                continue

            f_try = self.accum_f_sq(self.residual_modules, p_try, max_batches=max_batches)
            if not torch.isfinite(f_try).item():
                step *= shrink
                continue
            phi_try = 0.5 * float(f_try)

            if phi_try <= phi0 + c1 * dphi_proj:
                return step, p_try, f_try

            step *= shrink

        return 0.0, p, f


# ======================================================================
# Pure function — no self dependency
# ======================================================================
def _lbfgs_two_loop(
    g: Tensor,
    S: list[Tensor],
    Y: list[Tensor],
    rho: list[float],
) -> Tensor:
    """L-BFGS two-loop recursion.  Returns the descent direction ``d = -H_k g``."""
    q = g.clone()
    m = len(S)
    alphas: list[float] = []

    # backward pass
    for i in range(m - 1, -1, -1):
        a_i = rho[i] * _real_ip(S[i], q)
        alphas.append(a_i)
        q.add_(Y[i], alpha=-a_i)
    alphas.reverse()

    # initial Hessian scaling:  H_0 = gamma I
    if m > 0:
        sy = _real_ip(S[-1], Y[-1])
        yy = _real_ip(Y[-1], Y[-1])
        gamma = sy / (yy + 1e-30)
        gamma = max(gamma, 1e-12)
    else:
        gamma = 1.0 / (float(g.norm()) + 1e-16)

    r = q * gamma

    # forward pass
    for i in range(m):
        b_i = rho[i] * _real_ip(Y[i], r)
        r.add_(S[i], alpha=(alphas[i] - b_i))

    return -r
