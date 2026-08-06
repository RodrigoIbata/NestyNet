# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from .base import Segmented_Base_Model
from .builder import register


@register
class G_WNs_Model_varpro(Segmented_Base_Model):
    """
    Weight-normalised single-layer soft-plus network that feeds its
    non-linear basis into a (regularised) linear VarPro solve.

    Segment layout (per output):
        ┌───────────── seg_width × ─────────────┐
        [  b   |   c   |   K (Nx-vector) ]_segment
    """
    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=None, a_piece_decay_factor=0.01):
        self.seg_width = Nx_size if seg_width is None else seg_width
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=self.seg_width, a_piece_decay_factor=a_piece_decay_factor)  # parent class initialization

        self.lambda_rule = None           # scalar or callable(H_raw)->scalar or (O,)
        self.differentiate_lambda = True  # include dλ terms in JVP/VJP (adaptor-compatible)

    _flag_overrides = dict(use_WNs=True)

    # --------------------------------------------------------------------- #
    #                 ---------- low-level utilities ----------              #
    # --------------------------------------------------------------------- #
    @staticmethod
    def _basis_forward(x, b, c, K, eps=1e-12):
        """
        Forward pass of the weight-normalised basis network.

        x : (B , Nx)           b,c : (O , W , S)           K : (O , Nx , W , S)
        returns
            G      : (B , O , W*S)
            cache  : dict needed by the analytic JVP / VJP
        """
        r   = (K.square().sum(1, keepdim=True) + eps).sqrt()          # (O,1,W,S)
        Kv  = K / r                                                   # unit vectors
        g   = c.exp()                                                 # (O,W,S)

        # dot-product  x  ·  K      -->  (B,O,W,S)
        u   = torch.einsum('bm,omws->bows', x, K)

        z   = b + (g * u / r.squeeze(1))                              # broadcast OK
        G   = torch.nn.functional.softplus(z)                         # (B,O,W,S)

        cache = dict(sig=torch.sigmoid(z),  r=r.squeeze(1), u=u,
                    g=g, Kv=Kv, K=K, x=x)
        return G.reshape(x.size(0), b.size(0), -1), cache             # (B,O,Q)

    @staticmethod
    def _basis_jvp(vx, vb, vc, vK, cache, eps=1e-12):
        """
        Analytic JVP   J·v   for the basis network.  Returns (B,O,W,S).
        """
        sig,r,u,g,Kv,K,x = (cache[k] for k in ('sig','r','u','g','Kv','K','x'))
        jvp = 0
        if vx is not None:
            jvp += sig * torch.einsum('bm,omws->bows', vx, g.unsqueeze(1)*Kv)
        if vb is not None:
            jvp += sig * vb
        if vc is not None:
            jvp += sig * g * (u/r) * vc
        if vK is not None:
            lam  = sig * g / (r.pow(3) + eps)                 # (B,O,W,S)
            r2   = r.pow(2)                                   # (O,W,S)
            dot1 = torch.einsum('bm,omws->bows', x, vK)       # x·vK      (B,O,W,S)
            dot2 = (K * vK).sum(1)                            # K·vK      (O,W,S)  ← FIX
            jvp += lam * (r2 * dot1 - u * dot2)
        return jvp                                                     # (B,O,W,S)

    @staticmethod
    def _basis_vjp(barG, cache, eps=1e-12):
        """
        Analytic VJP   Jᵀ·w   for the basis network.
        barG shape (B,O,Q) or (B,O,W,S) - both are accepted.
        Returns adjoints in a dict {dx, db, dc, dK}.
        """
        sig,r,u,g,Kv,K,x = (cache[k] for k in ('sig','r','u','g','Kv','K','x'))
        barG = barG.view_as(sig)                                       # (B,O,W,S)
        tmp  = barG * sig                                              # (B,O,W,S)

        # dx ----------------------------------------------------------
        dx = torch.einsum('bows,omws->bm', tmp * g, Kv)                # (B,Nx)

        # db, dc ------------------------------------------------------
        db = tmp
        dc = tmp * g * (u/r)

        # dK ----------------------------------------------------------
        lam   = tmp * g / (r.pow(3) + eps)                             # (B,O,W,S)
        r2    = r.pow(2)                                               # (O,W,S)
        x_exp = x[:, None, :, None, None]                              # (B,1,Nx,1,1)
        inner = r2[None, None] * x_exp - u[:, :, None] * K[None]       # (B,O,Nx,W,S)
        dK    = (lam[:, :, None] * inner).sum(0)                       # (O,Nx,W,S)

        return dict(dx=dx, db=db, dc=dc, dK=dK)

    # Helper: resolve λ (scalar or callable) -> (O,)
    def _resolve_lambda_vec(self, H_raw, lambda_reg):
        rule = self.lambda_rule if callable(self.lambda_rule) else lambda_reg
        lam = rule(H_raw) if callable(rule) else rule      # () or (O,) or scalar
        lam = H_raw.new_tensor(lam)                        # coerce dtype/device
        if lam.ndim == 0: lam = lam.expand(H_raw.size(0))
        return lam                                   # (O,)

    # ---- small helper: solve H x = rhs, reusing a cached Cholesky --------
    def _H_solve(self, cache: dict, rhs: torch.Tensor,
                 H_override: torch.Tensor | None = None,
                 L_override: torch.Tensor | None = None) -> torch.Tensor:
        """
        Solve (batched) linear systems with H from `cache`, optionally overriding H/L.
        Accepts rhs shaped (O,p) or (O,p,k) or (p) or (p,k); returns same rank, with last dim = k (or squeezed if k=1).
        """
        H = H_override if H_override is not None else cache['H']           # (O,p,p) or (1,p,p)
        L = L_override if L_override is not None else cache.get('H_chol')  # (O,p,p) or None

        # normalize rhs to (..., p, k)
        squeeze_last = False
        if rhs.dim() == 1: rhs2, squeeze_last = rhs.unsqueeze(-1), True
        elif rhs.dim() == 2: rhs2, squeeze_last = rhs.unsqueeze(-1), True
        else: rhs2 = rhs
        sol = (torch.cholesky_solve(rhs2, L) if L is not None else torch.linalg.solve(H, rhs2))
        return sol.squeeze(-1) if squeeze_last else sol

    def _take_output(self, T, o: int):
        """
        Return a tensor that contains only output index *o*.

        If T has shape (B , O , …) → slice dim 1;
        If T has shape (O, …)      → slice dim 0;
        Otherwise leave T unchanged.
        """
        if T.ndim >= 2 and T.shape[1] == self.Nout_size:   # (B,O,…)
            return T[:, o:o+1]
        if T.shape[0] == self.Nout_size:                   # (O,…)
            return T[o:o+1]
        return T

    def _split_segments(self):
        """Return (b,c,K) tensors shaped exactly as utilities expect."""
        _, b_p, c_p, K_p = self.get_parameters()
        b = torch.stack(b_p, -1).reshape(self.Nout_size, self.seg_width, -1)
        c = torch.stack(c_p, -1).reshape(self.Nout_size, self.seg_width, -1)
        K = (torch.stack(K_p, -1)
                .reshape(self.Nout_size, self.Nx_size, self.seg_width, -1))
        return b, c, K                                              # (O,W,S*)

    # --------------------------------------------------------------------- #
    #                           public API                                   #
    # --------------------------------------------------------------------- #
    # -- 1. Pure basis ------------------------------------------------------
    def G_forward(self, x):
        b,c,K  = self._split_segments()
        G,_    = self._basis_forward(x, b, c, K)
        return G                                                    # (B,O,Q)

    def analytic_G_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the **basis** network.

        v is packed per-segment  [δb, δc, δK_flat].
        Returns (B , W*S) for one output or (B , O*W*S) for all.
        """
        Nx, W, S = self.Nx_size, self.seg_width, cache['S']
        Pseg     = W * (2 + Nx)

        # -------- helper -------------------------------------------------
        def _unpack(v_flat, many_out):
            """
            Turn the flat vector(s) into   vb, vc, vK   with the axis order
            expected by _basis_jvp:  (O , W , S)  and  (O , Nx , W , S)
            """
            if many_out:                                   # v_flat (O , S*Pseg)
                v_flat = v_flat.view(self.Nout_size, S, Pseg)
                vb, vc, vK = v_flat.split((W, W, W*Nx), -1)   # (O,S,W) / (O,S,Nx*W)
                vb = vb.permute(0, 2, 1)                      # -> (O,W,S)
                vc = vc.permute(0, 2, 1)
                vK = vK.view(self.Nout_size, S, Nx, W)        # (O,S,Nx,W)
                vK = vK.permute(0, 2, 3, 1)                   # -> (O,Nx,W,S)
            else:                                             # v_flat (S*Pseg,)
                v_flat = v_flat.view(S, Pseg)
                vb, vc, vK = v_flat.split((W, W, W*Nx), -1)   # (S,W) / (S,Nx*W)
                vb = vb.t().unsqueeze(0)                      # (1,W,S)
                vc = vc.t().unsqueeze(0)                      # (1,W,S)
                vK = vK.view(S, Nx, W)                        # (S,Nx,W)
                vK = vK.permute(1, 2, 0).unsqueeze(0)         # (1,Nx,W,S)
            return vb, vc, vK

        many = out_dim is None
        vb, vc, vK = _unpack(v, many)

        # ---------------- select appropriate slice of the cache --------------
        cache_b = cache['basis'] if many else {
            k: self._take_output(t, out_dim) for k, t in cache['basis'].items()
        }

        # ---------------- analytic JVP (works for 1 or many outputs) ---------
        jvp = self._basis_jvp(None, vb, vc, vK, cache_b)      # (B,O,W,S)
        if not many:
            jvp = jvp[:, 0]                                   # (B,W,S)

        return jvp.reshape(jvp.size(0), -1)

    def analytic_G_vjp_from_cache(self, cache, v, *,
                                out_dim=None,
                                v_is_per_basis=False):
        """
        Vector-Jacobian product of the **basis** network.
        By default packs the result into (O , S*Pseg).
        """
        B = cache['x'].size(0)
        Q = self.seg_width * cache['S']
        if out_dim is None:
            v = v.view(B, self.Nout_size, Q)
            cache_b = cache['basis']
        else:                           # ----- single output -----
            o = out_dim
            v = v.view(B, 1, Q)
            cache_b = {k: self._take_output(t, o) for k, t in cache['basis'].items()}

        vjp = self._basis_vjp(v, cache_b)            # dict

        if v_is_per_basis:                           # raw tensors requested
            return vjp

        # pack [b,c,K] for each segment
        Nx,W,S = self.Nx_size, self.seg_width, cache['S']
        Pseg   = W*(2+Nx)
        db = vjp['db'].sum(0).permute(0,2,1)         # (O,S,W)
        dc = vjp['dc'].sum(0).permute(0,2,1)
        dK = vjp['dK'].permute(0,3,1,2).reshape(-1,S,Nx*W)  # (O,S,Nx*W)
        packed = torch.cat((db,dc,dK), -1).reshape(-1,S*Pseg)
        return packed if out_dim is None else packed[0]

    # -- 2. Complete model
    def forward(self, x, y=None, *,
                lambda_reg: float = 1e-4,
                mu_reg: float = 1e-6):
        """
        VarPro forward pass.

        * If `y` is supplied     → fit the linear part (compute β) and return ŷ.
        * If `y` is **not** given
            - and a valid β is cached → reuse it and return ŷ
            - otherwise               → raise.
        """

        # ---------- always build Φ(x; θ_non-lin) -------------------------------
        b, c, K  = self._split_segments()
        G, basis = self._basis_forward(x, b, c, K)           # (B,O,Q)
        B, O, Q  = G.shape
        Φ        = torch.cat((G, torch.ones(B, O, 1, dtype=G.dtype,
                                            device=G.device)), dim=-1)  # (B,O,p)

        # ----------------------------------------------------------------------
        if y is None:
            # ---- prediction-only mode ---------------------------------------
            if (getattr(self, "_cache", None) is None
                or self._cache.get("beta") is None):
                raise RuntimeError("VarPro β has not been fitted - "
                                "call forward(x, y) once first.")
            β = self._cache["beta"]                              # (O,p)
            return (Φ * β.unsqueeze(0)).sum(-1)                  # ŷ (B,O)

        # ----------------------------------------------------------------------
        #                fitting mode  (y is provided)                           #
        # ----------------------------------------------------------------------
        H_raw  = torch.einsum('bop,boq->opq', Φ, Φ)              # (O,p,p)
        H_diag = torch.diag_embed(torch.diagonal(H_raw, 0, -2, -1))
        lam_vec = self._resolve_lambda_vec(H_raw, lambda_reg)     # (O,)
        H0     = H_raw + lam_vec.view(-1,1,1) * H_diag
        rhs    = torch.einsum('bop,bo->op', Φ, y)

        # ---------- robust solve with adaptive μ (Cholesky fast-path) -------
        eye = torch.eye(H0.size(-1), dtype=H0.dtype, device=H0.device)[None]
        μ   = float(mu_reg)
        H   = None
        L   = None
        for _ in range(8):  # try up to 8 decades
            H_try = H0 + μ * eye
            L_ex, info = torch.linalg.cholesky_ex(H_try)
            if int(info.max()) == 0:
                L = L_ex
                H = H_try
                β = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
                break
            μ *= 10.0
        else:
            H = H0 + μ * eye
            β = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)

        # ---------- cache everything for JVP / VJP ----------------------------
        self._cache = dict(x=x, y=y,
                        lambda_reg=lam_vec, mu_reg=μ,
                        phi=Φ,
                        H_raw=H_raw,
                        H=H,
                        H_chol=L,
                        beta=β,
                        S=b.size(-1),
                        basis=basis)

        # ---------- prediction ------------------------------------------------
        return (Φ * β.unsqueeze(0)).sum(-1)                       # ŷ (B,O)

    # -- 3. Build cache for *arbitrary* subset of segments -------------------
    def build_cache(self, data, segments, lambda_reg=1e-4, mu_reg: float = 1e-6):
        """
        *segments* is a list/1-D tensor of segment indices to keep.
        Returned cache is compatible with the analytic JVP/VJP wrappers above.
        """
        # Accept (x, y[, y_sigma]) for provider compatibility. Weighted VarPro
        # is not implemented here, so preserve the current unweighted solve.
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data
            elif len(data) >= 3:
                x, y = data[0], data[1]
            else:
                raise ValueError("data tuple must have at least 2 elements")
        else:
            raise ValueError("data must be a tuple (x, y) or (x, y, y_sigma)")
        W, Nx   = self.seg_width, self.Nx_size
        S       = len(segments)
        seg_t = torch.as_tensor(segments, device=x.device)
        b,c,K = self._split_segments()                       # full tensors
        b,c   = b.index_select(-1, seg_t), c.index_select(-1, seg_t)
        K     = K.index_select(-1, seg_t)
        W     = self.seg_width

        Pseg = W * (2 + Nx)

        G, basis = self._basis_forward(x, b, c, K)
        B,O,Q = G.shape
        ones  = torch.ones(B, O, 1, dtype=G.dtype, device=G.device)
        phi   = torch.cat((G, ones), -1)

        H_raw = torch.einsum('bop,boq->opq', phi, phi)
        D     = torch.diag_embed(torch.diagonal(H_raw, 0, dim1=-2, dim2=-1))
        lam_vec = self._resolve_lambda_vec(H_raw, lambda_reg)     # (O,)
        rhs   = torch.einsum('bop,bo->op', phi, y)

        # --- (3) Precompute ∂λ/∂H once per cache (perf) --------------------
        lam_grad_H = None
        lam_grad_H_sym = None
        if self.differentiate_lambda and callable(self.lambda_rule):
            with torch.enable_grad():
                H_req = H_raw.detach().requires_grad_(True)
                ltmp = self.lambda_rule(H_req)                     # () or (O,)
                if ltmp.ndim == 0: ltmp = ltmp.expand(H_req.size(0))
                gH = torch.autograd.grad(ltmp, H_req,
                                        grad_outputs=torch.ones_like(ltmp),
                                        retain_graph=False)[0]     # (O,p,p)
            lam_grad_H = gH.detach()
            lam_grad_H_sym = 0.5 * (lam_grad_H + lam_grad_H.transpose(-1, -2))

        eye_p = torch.eye(H_raw.size(-1), dtype=H_raw.dtype, device=H_raw.device)[None]
        μ     = float(mu_reg)
        H     = None
        L     = None
        for _ in range(8):
            H_try = H_raw + lam_vec.view(-1,1,1) * D + μ * eye_p
            L_ex, info = torch.linalg.cholesky_ex(H_try)
            if int(info.max()) == 0:
                L = L_ex
                H = H_try
                beta = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
                break
            μ *= 10.0
        else:
            H = H_raw + lam_vec.view(-1,1,1) * D + μ * eye_p
            beta = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)

        return {
            'SegmentedModel': True,
            'S':     S,
            'Pseg':  Pseg,
            'W':     W,
            'O':     O,
            'x':     x.contiguous(),
            'y':     y.contiguous(),
            'lambda_reg': lam_vec,
            'phi':   phi,
            'mu_reg':   μ,
            'H_raw': H_raw,
            'H':     H,
            'H_chol': L,
            'beta':  beta,
            'basis': basis,
            'lam_grad_H': lam_grad_H,
            'lam_grad_H_sym': lam_grad_H_sym,
        }

    # -- 4. Analytic JVP for full VarPro map ---------------------------------
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the *full* VarPro function.

        v : packed parameter perturbation (same convention as *_G_* methods)
        """
        phi,H,beta,y,lam = cache['phi'],cache['H'],cache['beta'],cache['y'],cache['lambda_reg']
        B,O,p = phi.shape
        Q = p-1                                                # basis size

        # slice requested output
        if out_dim is not None:
            o  = out_dim
            phi,H,beta,y = phi[:,o:o+1], H[o:o+1], beta[o:o+1], y[:,o:o+1]
            lam = lam[o:o+1]
            O=1

        # dG
        dG = self.analytic_G_jvp_from_cache(cache, v, out_dim)
        dG = dG.view(B,O,Q)
        dphi = torch.cat((dG, torch.zeros_like(phi[...,:1])), -1)

        dH_raw = torch.einsum('bop,boq->opq', dphi, phi) + torch.einsum('bop,boq->opq', phi, dphi)
        diag_dH = torch.diagonal(dH_raw, 0, -2, -1)                   # (O,p)
        D_raw   = torch.diagonal((cache['H_raw'] if out_dim is None else cache['H_raw'][o:o+1]), 0, -2, -1)  # (O,p)

        dH = dH_raw + lam.view(-1,1,1) * torch.diag_embed(diag_dH)    # λ·diag(diag dH_raw)

        if self.differentiate_lambda and callable(self.lambda_rule):
            gH_all = cache.get('lam_grad_H', None)
            if gH_all is not None:
                gH = gH_all if out_dim is None else gH_all[o:o+1]      # (O,p,p)
                dlam = (gH * dH_raw).sum(dim=(-1,-2))                  # (O,)
            else:
                with torch.enable_grad():
                    Hreq = (cache['H_raw'] if out_dim is None else cache['H_raw'][o:o+1]).detach().requires_grad_(True)
                    ltmp = self.lambda_rule(Hreq)                      # () or (O,)
                    if ltmp.ndim == 0: ltmp = ltmp.expand(Hreq.size(0))
                    gH   = torch.autograd.grad(ltmp, Hreq,
                                              grad_outputs=torch.ones_like(ltmp),
                                              retain_graph=False)[0]   # (O,p,p)
                dlam = (gH * dH_raw).sum(dim=(-1,-2))                  # (O,)
            dH  += torch.diag_embed(dlam.view(-1,1) * D_raw)           # + dλ·diag(diag H_raw)

        drhs   = torch.einsum('bop,bo->op', dphi, y)
        db_rhs = drhs - torch.einsum('opq,oq->op', dH, beta)
        dbeta  = self._H_solve(cache, db_rhs, H_override=H, L_override=(cache.get('H_chol', None) if out_dim is None else (cache.get('H_chol', None)[o:o+1] if cache.get('H_chol', None) is not None else None)))
        out    = torch.einsum('bop,op->bo', dphi, beta) + torch.einsum('bop,op->bo', phi, dbeta)
        return out if out_dim is None else out[:,0]

    # -- 5. Analytic VJP for full VarPro map ---------------------------------
    def analytic_vjp_from_cache(self, cache, w, *, out_dim=None):
        """
        Vector-Jacobian product for the *full* VarPro function.
        w : (B,O)  or (B,) if a single output is chosen.
        """
        phi,H,beta,lam = cache['phi'],cache['H'],cache['beta'],cache['lambda_reg']
        y = cache['y']; B,O,p = phi.shape; Q=p-1
        if out_dim is not None:
            o = out_dim
            phi  = phi[:,o:o+1]; H = H[o:o+1]; beta = beta[o:o+1]; y = y[:,o:o+1]
            w    = w.view(B,1); lam = lam[o:o+1]

        z     = torch.einsum('bop,bo->op', phi, w)                          # Φᵀ w
        u_lin = self._H_solve(cache, z, H_override=H, L_override=(cache.get('H_chol', None) if out_dim is None else (cache.get('H_chol', None)[o:o+1] if cache.get('H_chol', None) is not None else None)))
        s     = w - torch.einsum('bop,op->bo', phi, u_lin)                   # (I-ΦH⁻¹Φᵀ)w
        r     = y - torch.einsum('bop,op->bo', phi, beta)

        betaG = beta[...,:Q]; uG = u_lin[...,:Q]; G = phi[...,:Q]
        lamB  = lam.view(1,-1,1)

        barG  =  s.unsqueeze(-1) * betaG.unsqueeze(0) \
            +  r.unsqueeze(-1) * uG   .unsqueeze(0) \
            -  2 * lamB * (uG.unsqueeze(0) * betaG.unsqueeze(0) * G)

        # ---- extra term when λ is callable: g3  -----------------------------------
        if self.differentiate_lambda and callable(self.lambda_rule):
            Dvec     = torch.diagonal((cache['H_raw'] if out_dim is None else cache['H_raw'][o:o+1]), 0, -2, -1)  # (O,p)
            Ub       = self._H_solve(cache, Dvec * beta, H_override=H, L_override=(cache.get('H_chol', None) if out_dim is None else (cache.get('H_chol', None)[o:o+1] if cache.get('H_chol', None) is not None else None)))  # (O,p)
            tmp      = torch.einsum('bop,op->bo', phi, Ub)                     # (B,O)
            s_vec    = -(w * tmp).sum(dim=0)                                   # (O,)
            gH_sym_all = cache.get('lam_grad_H_sym', None)
            if gH_sym_all is not None:
                gH_sym = gH_sym_all if out_dim is None else gH_sym_all[o:o+1]  # (O,p,p)
                S = s_vec.view(-1,1,1) * gH_sym                                 # (O,p,p)
                gphi = 2.0 * torch.einsum('bop,opq->boq', phi, S)               # (B,O,p)
                barG += gphi[...,:Q]
            else:
                with torch.enable_grad():
                    Htmp    = torch.einsum('bop,boq->opq', phi, phi)            # (O,p,p)
                    Hreq    = Htmp.detach().requires_grad_(True)
                    ltmp    = self.lambda_rule(Hreq)                            # () or (O,)
                    if ltmp.ndim == 0: ltmp = ltmp.expand(Hreq.size(0))
                    gH      = torch.autograd.grad(ltmp, Hreq,
                                                grad_outputs=torch.ones_like(ltmp),
                                                retain_graph=False)[0]          # (O,p,p)
                S = s_vec.view(-1,1,1) * gH                                     # (O,p,p)
                gphi = 2.0 * torch.einsum('bop,opq->boq', phi, S)               # (B,O,p)
                barG += gphi[...,:Q].detach()

        v = self.analytic_G_vjp_from_cache(cache, barG, out_dim=out_dim, v_is_per_basis=False)
        return v

    # -- 6. Dense and diagonal Gauss-Newton / LM Hessian JᵀJ
    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Explicit Gauss-Newton / LM Hessian H = JᵀJ.

        Parameters
        ----------
        cache : dict                 # from build_cache
        out_dim : int | None
            None  -> all outputs,  shape (O , P , P)
            k     -> only output k, shape (1 , P , P)

        Returns
        -------
        Tensor with dtype = self.dtype
        """
        P  = cache['S'] * cache['Pseg']              # parameters per output
        eye = torch.eye(P, dtype=self.dtype, device=cache['x'].device)

        if out_dim is None:               # ---- all outputs
            O = cache['O']
            H = torch.empty(O, P, P, dtype=self.dtype, device=eye.device)
            for o in range(O):                       # O is usually tiny (≤ 5-10)
                cols = []
                for j in range(P):
                    y   = self.analytic_jvp_from_cache(cache,
                                                        eye[j],
                                                        out_dim=o)
                    col = self.analytic_vjp_from_cache(cache,
                                                        y,
                                                        out_dim=o)
                    cols.append(col)
                H[o] = torch.stack(cols, dim=-1)     # (P , P)
            return H

        # ---- single output -------------------------------------------------
        o = out_dim
        cols = []
        for j in range(P):
            y   = self.analytic_jvp_from_cache(cache, eye[j], out_dim=o)
            col = self.analytic_vjp_from_cache(cache,  y,   out_dim=o)
            cols.append(col)
        H_o = torch.stack(cols, dim=-1).unsqueeze(0)        # (1 , P , P)
        return H_o

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of JᵀJ in **O(P)** memory and time.

        Uses ‖J e_j‖², calling the existing analytic JVP once per parameter.
        """
        P   = cache['S'] * cache['Pseg']
        eye = torch.eye(P, dtype=self.dtype, device=cache['x'].device)

        if out_dim is None:               # ---- all outputs
            O  = cache['O']
            diag = torch.empty(O, P, dtype=self.dtype, device=eye.device)
            for o in range(O):
                d = []
                for j in range(P):
                    y = self.analytic_jvp_from_cache(cache,
                                                     eye[j],
                                                     out_dim=o)
                    d.append((y*y).sum())            # scalar
                diag[o] = torch.stack(d)
            return diag

        # ---- single output -------------------------------------------------
        o  = out_dim
        d  = []
        for j in range(P):
            y = self.analytic_jvp_from_cache(cache, eye[j], out_dim=o)
            d.append((y*y).sum())
        return torch.stack(d).unsqueeze(0)            # (1 , P)
