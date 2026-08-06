# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.optimizer.registry import provider_offset


class VarProAdaptor(torch.nn.Module):
    """
    Wraps a *non-linear* network g(·;θ) whose output dim = `n_out`
    and eliminates a linear head  ŷ = [g(x;θ), 1] · beta
    (or without the bias term).

    Analytically provides residuals, vjp, jvp, diag, dense.

    Notes on dimensions
    -------------------
    * `expected_n_out` refers to the number of columns in f(x;θ) (the nonlinear features).
      With `bias=True`, the design X has p = expected_n_out + 1 columns; otherwise p = expected_n_out.
    * `target_dim` refers to the number of columns in y (and ŷ).
    * `shape_policy` controls how to handle mismatches:
         'strict' (default): raise an informative error,
         'clip'            : drop extra columns on the right,
         'pad'             : right-pad with zeros to the requested size.
    """

    def __init__(self, seg_adaptor, *,
                 bias: bool = True,
                 lambda_reg = 0.,
                 expected_n_out: int | None = None,
                 target_dim: int | None = None,
                 shape_policy: str = "strict"):
        super().__init__()                                 # register as Module
        self.skip_jac_sanity = True     # VarPro JVP not compatible with TSOP FD check
        self.base   = seg_adaptor       # SegmentedAdaptor | AutogradAdaptor
        self.bias   = bias
        self.lam  = lambda_reg          # scalar OR callable(H_raw)->scalar
        self.expected_n_out = int(expected_n_out) if expected_n_out is not None else None
        self.target_dim     = int(target_dim)     if target_dim     is not None else None
        self.shape_policy   = str(shape_policy)

    # ---- small helper to solve H x = rhs, reusing Cholesky when present ----
    def _H_solve(self, cache, rhs: torch.Tensor) -> torch.Tensor:
        H  = cache['H']
        L  = cache.get('H_chol', None)
        if L is not None:
            # rhs may be 1-D or 2-D; cholesky_solve expects (..., p, k)
            rhs2 = rhs if rhs.dim() == 2 else rhs.unsqueeze(1)
            sol2 = torch.cholesky_solve(rhs2, L)
            return sol2 if rhs.dim() == 2 else sol2.squeeze(1)
        return torch.linalg.solve(H, rhs)

    def _P_loc(self, cache):
        return cache['S'] * cache['Pseg']

    # -------- helper: current λ --------------------------------------- #
    def _current_lam(self, H_raw):
        return self.lam(H_raw) if callable(self.lam) else self.lam

    # ------------------------------------------------------------------
    # delegation for parameters/buffers
    # ------------------------------------------------------------------
    def named_parameters(self, *a, **k): return self.base.named_parameters(*a, **k)
    def named_buffers(self, *a, **k):    return self.base.named_buffers(*a, **k)
    def num_parameters(self):            return self.base.num_parameters()

    # -------- helper: design matrix ----------------------------------- #
    def _design(self, f):                       # f ≡ g(x;θ)  [B,n_out]
        if self.bias:
            ones = torch.ones(f.size(0), 1, device=f.device, dtype=f.dtype)
            return torch.cat([f, ones], 1)      # [B, n_out+1]
        return f

    # -------- helper: normalize/validate shapes ---------------------- #
    def _apply_shape_contracts(self, X: torch.Tensor, y: torch.Tensor, *, where: str):
        """
        Enforce expected_n_out (features) and target_dim (y) constraints.
        Optionally clip/pad columns according to shape_policy.
        Returns possibly-adjusted (X, y).
        """
        B, p = X.shape
        f_cols = p - (1 if self.bias else 0)
        if self.expected_n_out is not None and f_cols != self.expected_n_out:
            if self.shape_policy == "clip" and f_cols > self.expected_n_out:
                # drop right-most feature columns before the bias, if any
                keep = self.expected_n_out + (1 if self.bias else 0)
                X = X[:, :keep]
                f_cols = self.expected_n_out
            elif self.shape_policy == "pad" and f_cols < self.expected_n_out:
                # pad feature columns with zeros (before the bias column)
                need = self.expected_n_out - f_cols
                padF = X.new_zeros(B, need)
                X = torch.cat([X[:, :f_cols], padF, X[:, f_cols:]], dim=1) if self.bias else torch.cat([X, padF], dim=1)
                f_cols = self.expected_n_out
            else:
                raise ValueError(
                    f"[VarPro] expected_n_out={self.expected_n_out}, got f_cols={f_cols} "
                    f"(bias={self.bias}) in {where}; shape_policy='{self.shape_policy}'."
                )

        # normalize y to (B, Ny)
        if y.dim() == 1:
            y = y.unsqueeze(1)
        B_y, Ny = y.shape
        if B_y != B:
            raise ValueError(f"[VarPro] batch size mismatch: X has B={B}, y has B={B_y} in {where}.")

        if self.target_dim is not None and Ny != self.target_dim:
            if self.shape_policy == "clip" and Ny > self.target_dim:
                y = y[:, :self.target_dim]
            elif self.shape_policy == "pad" and Ny < self.target_dim:
                padY = y.new_zeros(B, self.target_dim - Ny)
                y = torch.cat([y, padY], dim=1)
            else:
                raise ValueError(
                    f"[VarPro] target_dim={self.target_dim}, got Ny={Ny} in {where}; "
                    f"shape_policy='{self.shape_policy}'."
                )

        return X, y

    # ------------------------------------------------------------------ #
    # cache (built once per LM step)                                     #
    # ------------------------------------------------------------------ #
    def build_cache(self, data, **kw):
        cache = self.base.build_cache(data, **kw)       # adds f, x, y
        X     = self._design(cache['f'])                # (B,p)
        # enforce declared shapes early; also keeps cache['y'] consistent downstream
        X, y  = self._apply_shape_contracts(X, cache['y'], where="build_cache")

        H_raw = X.T @ X                                 # (p,p)
        lam   = self._current_lam(H_raw)                # scalar or callable
        if lam == 0:
            H = H_raw
            L = None
        else:
            # scale-aware ridge: add λ·diag(H_raw)
            H = H_raw + lam * torch.diag(torch.diag(H_raw))
            L = None
        # Try Cholesky fast-path; fall back if H is not SPD in edge cases
        try:
            L = torch.linalg.cholesky(H)
            beta = torch.cholesky_solve(X.T @ y, L)
        except Exception:
            beta = torch.linalg.solve(H, X.T @ y)
        y_hat = X @ beta

        cache.update({
            'X': X, 'beta': beta, 'y_hat': y_hat,
            'r': y - y_hat,
            'H': H, 'H_raw': H_raw, 'lam': lam,
            'H_chol': L
        })
        # keep y consistent for jvp/vjp paths
        cache['y'] = y
        return cache

    # ------------------------------------------------------------------
    # residuals (matrix-free path) - must accept the extra placeholder
    # ------------------------------------------------------------------
    def residuals(self, cache, data_unused=None, *, track_grad=False):
        r = cache['r']
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------
    # residuals_lm  (explicit-JTJ path, same signature as LossAdaptor)
    # ------------------------------------------------------------------
    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        """
        Called only by ExplicitJTJ fallback.  `model_fn(x)` already uses the
        correct parameters, so we can rebuild r on the fly.
        """
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            X = self._design(f)
            X, y = self._apply_shape_contracts(X, y, where="residuals_lm")
            H_raw = X.T @ X
            lam   = self._current_lam(H_raw)
            if lam == 0:
                H = H_raw
            else:
                H = H_raw + lam * torch.diag(torch.diag(H_raw))
            # robust solve for β
            try:
                L = torch.linalg.cholesky(H)
                beta = torch.cholesky_solve(X.T @ y, L)
            except Exception:
                beta = torch.linalg.solve(H, X.T @ y)
            y_hat = X @ beta
            r     = y - y_hat
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------ #
    # analytic J · v  (includes dλ term)                                 #
    # ------------------------------------------------------------------ #
    def jvp(self, cache, v, out_dim=None):
        P_loc   = cache['S'] * cache['Pseg']
        n_out   = cache['O']
        P_full  = P_loc * n_out

        # ------------------------------------------------------------
        # 1.  Make sure v is the full OSTP-length vector *once*.
        # ------------------------------------------------------------
        if v.numel() == P_full:
            v_full = v                             # already padded
        else:                                      # length 450 -> pad
            v_full = v.new_zeros(P_full)
            if out_dim is None:                    # replicate into all slices
                for k in range(n_out):
                    v_full[k*P_loc:(k+1)*P_loc] = v
            else:                                  # single-output call
                v_full[out_dim*P_loc:(out_dim+1)*P_loc] = v

        # ------------------------------------------------------------
        # 2.  Proceed exactly as before
        # ------------------------------------------------------------
        # base.jvp returns the residual form  (−∂f/∂p)·v
        # Flip the sign once so that Jfv =  +∂f/∂p · v
        Jfv = -self.base.jvp(cache, v_full, None)
        if Jfv.dim() == 1:
            Jfv = Jfv.view_as(cache['f'])

        dX = torch.cat([Jfv,
                        Jfv.new_zeros(Jfv.size(0), 1)], 1) if self.bias else Jfv

        X, y, beta  = cache['X'], cache['y'], cache['beta']
        H_raw, _H, lam = cache['H_raw'], cache['H'], cache['lam']

        dXTy   = dX.T @ y
        dH_raw = dX.T @ X + X.T @ dX

        # λ-term: dλ = ⟨∂λ/∂H_raw, dH_raw⟩
        if callable(self.lam):
            H_req = H_raw.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                lam_val = self.lam(H_req)
            grad_lam_H = torch.autograd.grad(lam_val, H_req,
                                             grad_outputs=torch.ones_like(lam_val))[0]
            dlam = (grad_lam_H * dH_raw).sum()
        else:
            dlam = 0.

        # Avoid forming D = diag(diag(H_raw)):
        # dH @ beta = dH_raw @ beta + lam*diag(dH_raw)·beta + dλ·diag(H_raw)·beta
        diag_dH_raw = torch.diag(dH_raw)                      # (p,)
        d_vec       = torch.diag(H_raw)                       # (p,)
        dH_beta = dH_raw @ beta + diag_dH_raw.unsqueeze(1) * (lam * beta) + d_vec.unsqueeze(1) * (dlam * beta)
        dBeta  = self._H_solve(cache, dXTy - dH_beta)
        Jy_v  = dX @ beta + X @ dBeta         # shape (B , Ny=1)

        # ----------------------------------------------------------------
        # Ignore out_dim: every call should see the same column vector.
        # ----------------------------------------------------------------
        # Residual r = y − ŷ  =>  J_r·v = −dŷ/dp·v
        return -Jy_v.squeeze(-1)               # always 1-D  (B,)

    # ------------------------------------------------------------------ #
    # analytic Jᵀ · w  (formula λ-consistent)                            #
    # ------------------------------------------------------------------ #
    def vjp(self, cache, w, out_dim=None):
        if out_dim is not None and w.dim() > 1: w = w[..., out_dim]
        if w.dim() == 1: w = w.unsqueeze(1)

        X, beta, r   = cache['X'], cache['beta'], cache['r']
        H_raw, _H, lam = cache['H_raw'], cache['H'], cache['lam']
        p, n_y       = beta.shape
        n_out        = p-1 if self.bias else p

        w_expand = w @ (beta[:-1] if self.bias else beta).T
        g1 = self.base.vjp(cache, w_expand)

        z = X.T @ w
        u = self._H_solve(cache, z)           # H is symmetric
        coeff = r @ u.T - (X @ u) @ beta.T
        if self.bias: coeff = coeff[:, :n_out]
        g2 = self.base.vjp(cache, coeff)

        g_lam = 0
        lam_val = float(lam) if isinstance(lam, torch.Tensor) else lam
        if lam_val != 0.0:
            # diag(U βᵀ): elementwise product along n_y then sum → (p,)
            diag_UBt = (u * beta).sum(dim=1)             # shape: (p,)
            W_lam = -2.0 * lam_val * (X * diag_UBt.unsqueeze(0))  # (B,p)
            if self.bias: W_lam = W_lam[:, :n_out]
            g_lam = self.base.vjp(cache, W_lam)

        # ── extra λ-term (only if λ is callable) ─────────────────────────
        if callable(self.lam):
            # tmp = X H^{-1} (D β)  without forming D
            d   = torch.diag(H_raw).unsqueeze(1)        # (p,1)
            tmp = X @ self._H_solve(cache, d * beta)    # (B,n_y)
            s   = -(w * tmp).sum()                      # scalar

            # turn gradient tracking ON just for this block
            with torch.enable_grad():
                f      = cache['f'].detach().requires_grad_(True)
                X_tmp  = self._design(f)
                H_tmp  = X_tmp.T @ X_tmp
                lam_tmp= self.lam(H_tmp)
                grad_f = torch.autograd.grad(lam_tmp, f, retain_graph=False)[0]

            g3 = self.base.vjp(cache, s * grad_f.detach())
            return g1 + g2 + g_lam + g3

        return g1 + g2 + g_lam

    # ----- diag / dense ----------------------------------------------
    # reuse Explicit/MF JTJ on top of vjp+jvp:
    def diag(self, cache, out_dim=None):
        P = self._P_loc(cache)              # 450, not 1350
        eye = torch.eye(P, device=cache['x'].device, dtype=cache['x'].dtype)
        return torch.stack([(self.jvp(cache, eye[i], out_dim)**2).sum()
                            for i in range(P)])

    def dense(self, cache, out_dim=None):
        P = self._P_loc(cache)
        eye = torch.eye(P, device=cache['x'].device, dtype=cache['x'].dtype)
        cols = [self.jvp(cache, eye[i], out_dim).reshape(-1) for i in range(P)]
        J = torch.stack(cols, 1)            # (R , P)
        return J.T @ J

    # ---------- expose parameter blocks to the optimiser ------------------
    def blocks(self, block_size=None, shuffle=False):
        # keep the provider_offset mapping consistent
        if id(self) in provider_offset and id(self.base) not in provider_offset:
            provider_offset[id(self.base)] = provider_offset[id(self)]

        # anchor + span for this provider's slice
        off_self = provider_offset.get(id(self), provider_offset.get(id(self.base), 0))
        P = int(self.base.num_parameters())

        for blk in self.base.blocks(block_size, shuffle):
            # VarPro is coupled across outputs
            dm = blk.get("dimension_map")
            if dm is not None:
                blk["dimension_map"] = dm.new_full(dm.shape, -1)

            # Re-anchor maps to THIS provider's slice
            gm = blk.get("global_map", None)
            if torch.is_tensor(gm) and gm.numel() > 0 and P > 0:
                gm = gm.to(dtype=torch.long, device=gm.device)
                gm = ((gm - off_self) % P) + off_self
                blk["global_map"] = gm

                am = blk.get("analytic_map", None)
                if not (torch.is_tensor(am) and am.numel() == gm.numel()):
                    blk["analytic_map"] = gm
                else:
                    am = am.to(dtype=torch.long, device=gm.device)
                    blk["analytic_map"] = ((am - off_self) % P) + off_self

            # Optional invariant in debug:
            # if torch.is_tensor(blk["analytic_map"]):
            #     assert blk["analytic_map"].min() >= off_self and blk["analytic_map"].max() < off_self+P

            yield blk

    # ---------- belt-and-braces -------------------------------------------
    def pre_block(self, block, theta=None):
        am = getattr(block, "analytic_map", None)
        if not (torch.is_tensor(am) and am.numel() > 0):
            gm = getattr(block, "global_map", None)
            if torch.is_tensor(gm) and gm.numel() > 0:
                block.analytic_map = gm
        try:
            block.owner = id(self)  # harmless tag; ignored if unused
        except Exception:
            pass

