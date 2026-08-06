# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass

import torch

from nestynet.optimizer.gauss_newton_ops import JTJOperator, ScaledJTJ, SumJTJ

Tensor = torch.Tensor

@dataclass
class _Constraints:
    # All tensors are in the optimizer's **global PM-OSTP order**
    lower: torch.Tensor | None = None         # (P,)
    upper: torch.Tensor | None = None         # (P,)
    A_eq: torch.Tensor | None = None          # (m_eq, P)
    b_eq: torch.Tensor | None = None          # (m_eq,)
    C_ineq: torch.Tensor | None = None        # (m_in, P)
    d_ineq: torch.Tensor | None = None        # (m_in,)
    tol: float = 1e-8                         # feasibility tolerance
    penalty_rho: float = 1e3                  # for penalty fallback
    penalty_rho_max: float = 1e9
    penalty_growth: float = 10.0
    method: str = "range_space"               # 'range_space' | 'penalty'
    max_active_set_iters: int = 3

    def has_any(self) -> bool:
        return any(t is not None for t in (self.lower, self.upper, self.A_eq, self.C_ineq))

    def has_box(self) -> bool:
        return (self.lower is not None) or (self.upper is not None)

    def has_eq(self) -> bool:
        return self.A_eq is not None and self.b_eq is not None and self.A_eq.numel() > 0

    def has_ineq(self) -> bool:
        return self.C_ineq is not None and self.d_ineq is not None and self.C_ineq.numel() > 0

class ConstraintsMixin:

    def _require_orderable_parameters(self, constraint_kind: str) -> None:
        """Reject order constraints for complex parameter spaces explicitly."""
        if self.params and self.params[0].is_complex():
            raise TypeError(
                f"{constraint_kind} constraints require real-valued parameters; "
                "complex numbers have no compatible ordering."
            )

    # -------------------------------------------------------------------------
    # region Constraints
    # -------------------------------------------------------------------------
    def set_box_constraints(self, lower=None, upper=None):
        if lower is not None or upper is not None:
            self._require_orderable_parameters("Box")
        P = int(self.total_parameters); dev = self.device; dt = self.params[0].dtype
        def _vec(x, default):
            if x is None: return None
            t = torch.as_tensor(x, device=dev, dtype=dt).view(-1)
            return t.expand(P) if t.numel()==1 else t
        lo = _vec(lower, -float('inf')); up = _vec(upper, float('inf'))
        self.constraints.lower = lo
        self.constraints.upper = up

    def clear_box_constraints(self):
        self.constraints.lower = None
        self.constraints.upper = None

    def set_linear_constraints(self, A=None, b=None, *, method: str | None = None, tol: float | None = None, penalty_rho: float | None = None, max_active_set_iters: int | None = None):
        if A is None or b is None:
            self.constraints.A_eq = None; self.constraints.b_eq = None
        else:
            P = int(self.total_parameters); dev = self.device; dt = self.params[0].dtype
            A = torch.as_tensor(A, device=dev, dtype=dt)
            b = torch.as_tensor(b, device=dev, dtype=dt).view(-1)
            assert A.shape[1] == P, f"A_eq must have shape (m, {P}), got {tuple(A.shape)}"
            assert A.shape[0] == b.shape[0], "A_eq and b_eq incompatible shapes"
            self.constraints.A_eq = A
            self.constraints.b_eq = b
        if method is not None: self.constraints.method = str(method)
        if tol is not None: self.constraints.tol = float(tol)
        if penalty_rho is not None: self.constraints.penalty_rho = float(penalty_rho)
        if max_active_set_iters is not None: self.constraints.max_active_set_iters = int(max_active_set_iters)

    def tie_parameters(
        self,
        *,
        pairs=None,
        groups=None,
        append: bool = False,
        method: str = "range_space",
        tol: float | None = None,
        penalty_rho: float | None = None,
        max_active_set_iters: int | None = None,
    ):
        """
        Convenience API for exact equality ties in the global parameter vector.

        Each tie is encoded as a linear equality row:
            p[i] - p[j] = 0

        Parameters
        ----------
        pairs :
            Iterable of 2-tuples ``(i, j)``.
        groups :
            Iterable of index iterables. For each group ``[g0, g1, g2, ...]``,
            we add ties ``g0=g1``, ``g0=g2``, ...
        append :
            If True, append tie rows to existing equality constraints.
        method :
            Equality solver mode (`"range_space"` recommended for exact ties).
        """
        P = int(self.total_parameters)
        dev = self.device
        dt = self.params[0].dtype

        def _to_index(i_raw):
            if torch.is_tensor(i_raw):
                if int(i_raw.numel()) != 1:
                    raise ValueError(f"tie index tensor must be scalar, got shape={tuple(i_raw.shape)}")
                i = int(i_raw.item())
            else:
                i = int(i_raw)
            if i < 0:
                i += P
            if i < 0 or i >= P:
                raise IndexError(f"tie index {i} out of bounds for P={P}")
            return i

        rows = []

        if pairs is not None:
            for pair in pairs:
                if pair is None or len(pair) != 2:
                    raise ValueError("each tie pair must be length 2: (i, j)")
                i, j = _to_index(pair[0]), _to_index(pair[1])
                if i == j:
                    continue
                r = torch.zeros(P, device=dev, dtype=dt)
                r[i] = 1.0
                r[j] = -1.0
                rows.append(r)

        if groups is not None:
            for grp in groups:
                if grp is None:
                    continue
                g = [_to_index(v) for v in grp]
                if len(g) < 2:
                    continue
                anchor = g[0]
                for j in g[1:]:
                    if anchor == j:
                        continue
                    r = torch.zeros(P, device=dev, dtype=dt)
                    r[anchor] = 1.0
                    r[j] = -1.0
                    rows.append(r)

        A_new = torch.stack(rows, dim=0) if rows else None
        b_new = torch.zeros((len(rows),), device=dev, dtype=dt) if rows else None

        if append and self.constraints.has_eq():
            A_old = self.constraints.A_eq.to(device=dev, dtype=dt)
            b_old = self.constraints.b_eq.to(device=dev, dtype=dt)
            if A_new is None:
                A, b = A_old, b_old
            else:
                A = torch.cat([A_old, A_new], dim=0)
                b = torch.cat([b_old, b_new], dim=0)
        else:
            A, b = A_new, b_new

        self.set_linear_constraints(
            A=A,
            b=b,
            method=method,
            tol=tol,
            penalty_rho=penalty_rho,
            max_active_set_iters=max_active_set_iters,
        )

    def set_inequality_constraints(self, C=None, d=None, *, tol: float | None = None, max_active_set_iters: int | None = None):
        if C is None or d is None:
            self.constraints.C_ineq = None; self.constraints.d_ineq = None
        else:
            self._require_orderable_parameters("Inequality")
            P = int(self.total_parameters); dev = self.device; dt = self.params[0].dtype
            C = torch.as_tensor(C, device=dev, dtype=dt)
            d = torch.as_tensor(d, device=dev, dtype=dt).view(-1)
            assert C.shape[1] == P, f"C_ineq must have shape (m, {P}), got {tuple(C.shape)}"
            assert C.shape[0] == d.shape[0], "C_ineq and d_ineq incompatible shapes"
            self.constraints.C_ineq = C
            self.constraints.d_ineq = d
        if tol is not None: self.constraints.tol = float(tol)
        if max_active_set_iters is not None: self.constraints.max_active_set_iters = int(max_active_set_iters)

    def clear_linear_constraints(self):
        self.constraints.A_eq = None; self.constraints.b_eq = None

    def clear_inequality_constraints(self):
        self.constraints.C_ineq = None; self.constraints.d_ineq = None

    def _apply_box_constraints(self, p: Tensor, p_h: Tensor, p_h_lin: Tensor | None, lam: float):
        if not self.constraints.has_box():
            return p_h, p_h_lin, lam, False
        if p.is_complex():
            raise TypeError("Box constraints require real-valued parameters.")

        lower, upper = self.constraints.lower, self.constraints.upper
        # lazily build 1D bounds of correct length if user set only one side
        if lower is None:
            lower = torch.full((p.numel(),), -float('inf'), device=p.device, dtype=p.dtype)
        if upper is None:
            upper = torch.full((p.numel(),),  float('inf'), device=p.device, dtype=p.dtype)

        p_h_proj = torch.clamp(p_h, lower, upper)
        changed = not torch.allclose(p_h_proj, p_h)

        # adapt λ when many components hit bounds
        at_lower = torch.isclose(p_h_proj, lower, rtol=1e-6, atol=1e-12)
        at_upper = torch.isclose(p_h_proj, upper, rtol=1e-6, atol=1e-12)
        activity_ratio = (at_lower | at_upper).float().mean().item()
        if activity_ratio > 0.3:
            lam_new = lam * (1.0 + 2.0 * activity_ratio)
            if self.verbose:
                print(f"[LM] Box constraints active ({activity_ratio:.1%}), boosting λ: {lam:.2e} → {lam_new:.2e}")
            lam = lam_new

        if p_h_lin is not None:
            p_h_lin = torch.clamp(p_h_lin, lower, upper)

        return p_h_proj, p_h_lin, lam, changed

    def _apply_inequality_constraints(self, p: Tensor, p_h: Tensor, lam_eff: float) -> tuple[Tensor, list[int]]:
        """Project the candidate onto C p ≤ d via a simple add-only active set."""
        if not self.constraints.has_ineq():
            return p_h, []
        if p.is_complex():
            raise TypeError("Inequality constraints require real-valued parameters.")

        C, d = self.constraints.C_ineq, self.constraints.d_ineq
        tol  = float(self.constraints.tol)
        max_iter = int(self.constraints.max_active_set_iters)

        # Violations at the candidate
        viol = (C @ p_h) - d
        active = (viol > tol).nonzero(as_tuple=False).view(-1)
        if active.numel() == 0:
            return p_h, []

        # We'll need the global JTJ operator for this iteration
        if not getattr(self, "_A_ops_global", None):
            # very unlikely here; recompute gradient ops if missing
            _ = self._accum_gradient(self.residual_modules, p)
            if not getattr(self, "_A_ops_global", None):
                # last resort: accept projection-only
                lo = self.constraints.lower if self.constraints.lower is not None else torch.full_like(p_h, -float('inf'))
                up = self.constraints.upper if self.constraints.upper is not None else torch.full_like(p_h,  float('inf'))
                p_h_clip = torch.clamp(p_h, lo, up)
                return p_h_clip, active.tolist()

        # Build a global unscaled operator from the pieces
        Aop_unscaled = SumJTJ(self._A_ops_global)
        # Recreate the scaling choices to match _lm_linear_step
        # (diagonal and D_lm consistent with the core)
        if self.parameter_scaling:
            diag_JTJ_unscaled = Aop_unscaled.diag()
            s_raw = 1.0 / diag_JTJ_unscaled.sqrt().clamp_min(1e-12)
            lo, hi = torch.quantile(s_raw, torch.tensor([0.05, 0.95], dtype=s_raw.dtype, device=s_raw.device))
            S_diag = s_raw.clamp(lo, hi)
            Aop_scaled = ScaledJTJ(Aop_unscaled, S=S_diag)
            D_lm = torch.ones_like(S_diag)
            g0 = self.state.get("last_g", None)
            if g0 is None: g0 = self._accum_gradient(self.residual_modules, p)
            g_scaled = g0.to(p.device, p.dtype)
            g_scaled = S_diag * g_scaled
        else:
            S_diag = None
            Aop_scaled = Aop_unscaled
            D_lm = Aop_unscaled.diag().clamp_min(self.tiny).median()
            D_lm = Aop_unscaled.diag().clamp_min(D_lm)
            g0 = self.state.get("last_g", None)
            if g0 is None: g0 = self._accum_gradient(self.residual_modules, p)
            g_scaled = g0.to(p.device, p.dtype)

        # Active-set loop (add-only)
        act = active.clone()
        for _ in range(max_iter):
            C_act = C.index_select(0, act)
            d_act = d.index_select(0, act)

            # Solve equality-constrained subproblem w.r.t active set: C_act (p + h) = d_act
            # i.e. A_eq := C_act, b_eq := d_act
            # Temporarily install equality constraints and call the internal solver:
            A_eq_old, b_eq_old = self.constraints.A_eq, self.constraints.b_eq
            self.constraints.A_eq, self.constraints.b_eq = C_act, d_act

            h_corr, _, _ = self._lm_linear_step_eq_range_space(
                Aop_unscaled=Aop_unscaled,
                Aop_scaled=Aop_scaled,
                g_scaled=g_scaled,
                lam=lam_eff,
                D_lm=D_lm,
                S_diag=S_diag,
                x_prev=None,
                tiny=self.tiny,
                have_dense=False,
                p_base=p,
            )

            self.constraints.A_eq, self.constraints.b_eq = A_eq_old, b_eq_old

            p_try = p + h_corr

            # Check for new violations among inactives
            viol_try = (C @ p_try) - d
            newly = ((viol_try > tol) & (~torch.isin(torch.arange(C.shape[0], device=p.device), act))).nonzero(as_tuple=False).view(-1)
            if newly.numel() == 0:
                return p_try, act.tolist()

            # add the worst offender, then continue
            worst_local = torch.argmax(viol_try[newly])
            act = torch.cat([act, newly[worst_local].view(1)], dim=0)

        # If we get here, just return the last feasible attempt (or projected fallback)
        return p_try, act.tolist()

    @torch.no_grad()
    def _build_range_space_nystrom(self, mvH, D_lm, lam, P, dev, dt):
        """Build an adaptive FTU randomized-Nystrom preconditioner for the SPD
        inner operator ``H = A0 + lam*D`` of the equality range-space solve,
        sketched **once** and reused across all ``m+1`` inner solves (identical
        operator, differing RHS -- the ideal build-once/reuse case; the diagonal
        Jacobi preconditioner it replaces crawls on the ill-conditioned dual H).

        Sketches the damping-whitened *undamped* operator
        ``Ahat0 = D^{-1/2} A0 D^{-1/2}`` (obtained from ``mvH`` minus its
        ``lam*D`` part, so it needs no SPLA state and is coordinate-correct in
        the scaled/whitened range-space geometry) and grows the sketch rank
        until the first uncaptured eigenvalue drops to/below ``lam``.  Returns a
        callable ``M_inv(r) ~= H^{-1} r`` acting on ``(P,)`` or ``(P,k)``, or
        ``None`` to fall back to the diagonal preconditioner.  A preconditioner
        only affects PCG *speed*, not the solution, so it cannot change the step.
        """
        lam = float(lam)
        if int(P) <= 16 or not (lam > 0.0 and lam < 1e30):
            return None
        try:
            real_dtype = D_lm.real.dtype if D_lm.is_complex() else D_lm.dtype
            tiny = torch.finfo(real_dtype).tiny
            D = torch.as_tensor(D_lm, device=dev, dtype=real_dtype).reshape(-1)
            if int(D.numel()) == 1:
                D = D.expand(int(P)).clone()
            D = D.clamp(min=tiny)
            Dh = D.sqrt()
            k = int(min(max(int(getattr(self, "nystrom_rank_init", 32)), 32), int(P) - 8))
            k_cap = int(min(max(int(getattr(self, "nystrom_rank_max", 512)), 64), int(P) - 8))
            U = lam_hat = None
            while True:
                try:
                    gen = torch.Generator(device=dev); gen.manual_seed(0)
                    Om = torch.randn(int(P), k, generator=gen, device=dev, dtype=dt)
                except Exception:
                    Om = torch.randn(int(P), k, device=dev, dtype=dt)
                # Ahat0 @ Om = D^{-1/2} mvH(D^{-1/2} Om) - lam*Om   (the lam*D damping cancels)
                Wc = Om / Dh.unsqueeze(1)
                MW = torch.stack([mvH(Wc[:, j]) for j in range(k)], dim=1)
                Ahat_Om = MW / Dh.unsqueeze(1) - lam * Om
                U, lam_hat, tail_est, deficient = self._nystrom_factor(Om, Ahat_Om)
                if U is None or int(U.numel()) == 0 or int(lam_hat.numel()) == 0:
                    return None
                if float(tail_est) <= lam or bool(deficient) or k >= k_cap:
                    break
                k = min(k * 2, k_cap)
            d = (1.0 / (lam_hat + lam) - 1.0 / lam).to(dtype=dt)   # (r,)
            Ut = U.mH.contiguous()
            if isinstance(getattr(self, "state", None), dict):
                self.state["constraint_nystrom_rank"] = int(lam_hat.numel())
        except Exception:
            return None

        def M_inv(r):
            two = (r.dim() == 2)
            rw = (r / Dh.unsqueeze(1)) if two else (r / Dh)
            if two:
                z = U @ (d.unsqueeze(1) * (Ut @ rw)) + rw / lam
                return z / Dh.unsqueeze(1)
            z = U @ (d * (Ut @ rw)) + rw / lam
            return z / Dh
        return M_inv

    def _lm_linear_step_eq_range_space(
        self,
        *,
        Aop_unscaled: SumJTJ,
        Aop_scaled: JTJOperator,
        g_scaled: torch.Tensor,
        lam: float,
        D_lm: torch.Tensor,
        S_diag: torch.Tensor | None,
        x_prev: torch.Tensor | None,
        tiny: float,
        have_dense: bool,
        p_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int, torch.Tensor | None]:
        """
        Solve (H h = -g) with A h = b_r exactly, using range-space elimination.
        If parameter_scaling is on, everything here runs in the scaled variables h' and g'.
        Returns (h_unscaled, n_inner, pred_reduction w.r.t. unscaled geometry or None).
        """
        P = int(g_scaled.numel())
        dev, dt = g_scaled.device, g_scaled.dtype

        # Set up MV and solves for H' = (S H S) + λD'  (D' = I when scaling enabled)
        if self.parameter_scaling:
            def mvH(v):
                return Aop_scaled.matvec(v) + lam * D_lm * v
            # diagonal preconditioner in scaled space
            M_inv = 1.0 / (Aop_scaled.diag() + lam * D_lm).clamp_min(self.tiny)
        else:
            # no scaling: Aop_scaled is Aop_unscaled
            def mvH(v):
                return Aop_scaled.matvec(v) + lam * D_lm * v
            M_inv = 1.0 / (Aop_unscaled.diag() + lam * D_lm).clamp_min(self.tiny)

        # Build A' (scaled columns if scaling active), b_r
        A_eq = self.constraints.A_eq   # (m, P) unscaled columns
        b_eq = self.constraints.b_eq
        m = int(A_eq.shape[0])

        # b_r = b - A p  (always unscaled)
        p_ref = p_base if p_base is not None else self._flat_params()
        b_r   = (b_eq - (A_eq @ p_ref)).to(device=dev, dtype=dt)

        # Define matvecs for A' and A'^T in the **scaled** coordinate
        if self.parameter_scaling and (S_diag is not None):
            def AT_scaled(u):     # (m,) -> (P,)
                # A'^T u = S * (A^T u)
                return S_diag * (A_eq.mH @ u)
            def A_scaled(v):      # (P,) -> (m,)
                # A' v = A (S v)
                return A_eq @ (S_diag * v)
        else:
            def AT_scaled(u): return A_eq.mH @ u
            def A_scaled(v):  return A_eq  @ v

        # Build a Nystrom preconditioner for H' ONCE and reuse it across all
        # m+1 inner solves (identical SPD operator, differing RHS -- the ideal
        # build-once/reuse case).  The diagonal M_inv above is the fallback.
        M_precond = M_inv
        M_ny = self._build_range_space_nystrom(mvH, D_lm, lam, P, dev, dt)
        if isinstance(getattr(self, "state", None), dict):
            self.state["constraint_inner_precond"] = "nystrom" if M_ny is not None else "diagonal"
        if M_ny is not None:
            M_precond = M_ny

        # Inner solver for H' x = rhs.  Force base PCG to use our amortized
        # M_precond directly and disable the internal Nystrom route for these
        # solves: it would rebuild its own sketch per RHS, and declines anyway
        # in this scaled/whitened range-space geometry (lambda/damping state
        # mismatch).  A preconditioner only affects speed, not the solution.
        def solve_H(rhs, warm=None):
            rtol  = max(1e-6, min(0.1, lam/(lam+1)))
            atol  = 0.0
            x0    = None if warm is None else warm.clone()
            old_ny = getattr(self, "nystrom_enable", None)
            with self._spla_off():
                self.nystrom_enable = False
                try:
                    x, (its, _) = self._pcg(rhs, A=None, matvec=mvH, M_inv=M_precond, n=P,
                                            x0=x0, rtol=rtol, atol=atol, track=True, verbose=False)
                finally:
                    self.nystrom_enable = old_ny
            # solve_H(rhs) returns +H^{-1} rhs (so K = A H^{-1} A^T is positive
            # definite and the range-space Cholesky below succeeds as intended).
            return x, int(its)

        # 1) W  solves H' W = g_scaled
        W, its_W = solve_H(g_scaled)

        # 2) v_i solves H' v_i = A'^T e_i   => equivalently stack solves with columns of A'^T
        #    We'll do it one-by-one for simplicity; m is expected small.
        cols = []
        its_sum = its_W
        eye_m = torch.eye(m, device=dev, dtype=dt)
        for i in range(m):
            rhs_i = AT_scaled(eye_m[i])     # (P,)
            vi, its_i = solve_H(rhs_i)
            cols.append(vi)
            its_sum += its_i
        V = torch.stack(cols, dim=1)        # (P, m)

        # 3) K = A' V  and rhs = -b_r - A' W
        K   = A_scaled(V)                   # (m, m)
        K   = 0.5 * (K + K.mH)              # suppress roundoff asymmetry
        rhs = -b_r - A_scaled(W)            # (m,)

        # 4) Solve K μ = rhs  (small SPD, use Cholesky)
        try:
            L = torch.linalg.cholesky(K)
            y = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            mu = y
        except RuntimeError:
            # fall back to solve (it will pivot if needed)
            mu = torch.linalg.solve(K, rhs)

        # 5) h' = -W - V μ
        h_scaled = -W - V.matmul(mu)

        # Unscale to return h in the unscaled coordinate expected by callers
        h = (S_diag * h_scaled) if (self.parameter_scaling and (S_diag is not None)) else h_scaled

        # Predicted reduction (w.r.t. **unscaled** geometry) if needed
        pred_reduction = None
        if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
            JTJ_h = Aop_unscaled.matvec(h)    # JᵀJ h  (unscaled)
            g_unscaled = (g_scaled / S_diag) if (self.parameter_scaling and (S_diag is not None)) else g_scaled
            pred_reduction = (
                -torch.vdot(g_unscaled.reshape(-1), h.reshape(-1))
                - 0.5 * torch.vdot(h.reshape(-1), JTJ_h.reshape(-1))
            ).real

        return h, its_sum, pred_reduction
    # endregion Constraints
