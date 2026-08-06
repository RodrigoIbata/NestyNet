# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from .base import Segmented_Base_Model
from .builder import register


@register
class G_WN_Model(Segmented_Base_Model):
    """
    Weight-normalised single-layer soft-plus network.
    K = exp(s) * v ,  ‖v‖₂ = 1    (one *scalar* s + Nx-vector v per segment per output)
    """
    _flag_overrides = dict(use_WN=True)

    def forward(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
        c = torch.stack(c_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                   # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
        c = c.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)     # [Nout_size, Nx_size, seg_width*num_segments]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        z = torch.einsum('...m,omw->...ow', x, K_WN) + b    # [batch, Nout_size, seg_width*num_segments]
        softplus_z = self.act( z )                          # [batch, Nout_size, seg_width*num_segments]
        G = torch.einsum('ow,...ow->...o', a, softplus_z)   # [batch, Nout_size]

        return G

    def grad(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        c = torch.stack(c_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                        # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        c = c.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                          # [Nout_size, Nx_size, seg_width*num_segments]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K_WN) + b )      # [batch, Nout_size, Nx_size*num_segments]
        a_sigmoid = torch.einsum('ow,...ow->...ow', a, sigmoid)                  # [batch, Nout_size, Nx_size*num_segments]
        grad_G = torch.einsum('omw,...ow->...om', K_WN, a_sigmoid)               # [batch, Nout_size, Nx_size]

        return grad_G

    def grad_grad(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        c = torch.stack(c_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                        # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        c = c.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                          # [Nout_size, Nx_size, seg_width*num_segments]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K_WN) + b )           # [batch, Nout_size, Nx_size*num_segments]
        a_dsigmoid = torch.einsum('ow,...ow,...ow->...ow', a, sigmoid, 1 - sigmoid)   # [batch, Nout_size, Nx_size*num_segments]
        a_dsigmoid_Kt = torch.einsum('...ow,omw->...owm', a_dsigmoid, K_WN)
        grad_grad_G = torch.einsum('okl,...olm->...okm', K_WN, a_dsigmoid_Kt)         # i.e K.a*dsigmoid.K^T

        return grad_grad_G

    def _cache_from_x(self, x, segments):
        if x.ndim != 2:
            raise ValueError(f"G_WN_Model analytic Jacobians expect x with shape [B, Nx], got {tuple(x.shape)}.")
        dummy_y = torch.zeros(x.shape[0], self.Nout_size, device=x.device, dtype=x.dtype)
        return self.build_cache((x, dummy_y), segments)

    def analytic_jacobian(self, x, segments):
        with torch.no_grad():
            return self.analytic_jacobian_from_cache(self._cache_from_x(x, segments), out_dim=None)

    def analytic_jacobian_unedited(self, x, segments):
        # Legacy alias retained while the old code path is phased out.
        return self.analytic_jacobian(x, segments)

    def grad_analytic_jacobian(self, x, segments):
        with torch.no_grad():
            return self.grad_analytic_jacobian_from_cache(self._cache_from_x(x, segments), out_dim=None)

    def grad_analytic_jacobian_unedited(self, x, segments):
        # Legacy alias retained while the old code path is phased out.
        return self.grad_analytic_jacobian(x, segments)

    def build_cache(self, data, segments):
        # Accept (x, y[, y_sigma]) for provider compatibility. This model does
        # not currently apply y_sigma; uncertainty weighting is a separate contract.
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
        seg_t   = torch.as_tensor(segments, device=x.device)
        S       = len(segments)

        Pseg = W * (2 + Nx + 1) # The +1 is due to the c-term in the G_WN_Model

        # --- gather parameters only once ----------------------------------
        a_all, b_all, c_all, K_all = self.get_parameters()          # lists of len S_tot
        a = torch.stack(a_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        b = torch.stack(b_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        c = torch.stack(c_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        K = torch.stack(K_all, -1).reshape(self.Nout_size, Nx, W, -1).index_select(-1, seg_t)

        O = a.shape[0]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        # --- forward pieces -----------------------------------------------
        x_flat = x.reshape(-1, Nx)                           # [B, Nx]
        z      = torch.einsum('bm,omws->bows', x_flat, K_WN) + b
        sigma  = torch.sigmoid(z)
        soft   = self.act(z)

        G = torch.einsum('ows,bows->bo', a, soft)   # [B,O]

        return {
            'SegmentedModel': True,
            'S':     S,
            'Pseg':  Pseg,
            'W':     W,
            'O':     O,
            'x':     x_flat.contiguous(),
            'y':     y.contiguous(),
            'a':     a.contiguous(),
            'b':     b.contiguous(),
            'c':     c.contiguous(),
            'K':     K.contiguous(),
            'K_WN':  K_WN.contiguous(),
            'sigma': sigma.contiguous(),
            'soft':  soft.contiguous(),
            'f':     G.contiguous(),   # NOTE THIS IS CALLED f, NOT G, because it's the forward pass function
        }

    def _split_p(self, p_flat, *, W, S, Pseg, Nx, single_output: bool, O_dim_size: int):
        if single_output:
            pv = p_flat.view(S, Pseg)
            da, db, dc, dKf = pv.split([W, W, W, W * Nx], dim=1)
            da = da.unsqueeze(0)
            db = db.unsqueeze(0)
            dc = dc.unsqueeze(0)
            dK = dKf.view(S, Nx, W).unsqueeze(0)
        else:
            pv = p_flat.view(O_dim_size, S, Pseg)
            da, db, dc, dKf = pv.split([W, W, W, W * Nx], dim=2)
            dK = dKf.view(O_dim_size, S, Nx, W)

        da = da.permute(0, 2, 1).contiguous()       # [O, W, S]
        db = db.permute(0, 2, 1).contiguous()       # [O, W, S]
        dc = dc.permute(0, 2, 1).contiguous()       # [O, W, S]
        dK = dK.permute(0, 2, 3, 1).contiguous()    # [O, Nx, W, S]
        return da, db, dc, dK

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product  J·v   for the weight-normalised model.
        Parameter block order inside every segment:
            [a , b , c , K_flat]   → Pseg = W*(3 + Nx)
        """
        # ------------------------------------------------------------------ constants & cached tensors
        Nx   = self.Nx_size
        S    = cache['S']          # #segments requested
        W    = cache['W']          # seg-width
        Pseg = cache['Pseg']       # W*(3+Nx)
        O    = cache['O']          # #outputs in this cache

        x        = cache['x']          # [B, Nx]
        a_all    = cache['a']          # [O, W, S]
        b_all    = cache['b']          # [O, W, S]
        c_all    = cache['c']          # [O, W, S]
        K_all    = cache['K']          # [O, Nx, W, S]

        Kv_all   = K_all / (K_all.norm(dim=1, keepdim=True) + 1e-12)   # [O,Nx,W,S]
        g_all    = torch.exp(c_all)                                    # [O,W,S]
        g_by_r   = g_all / (K_all.norm(dim=1) + 1e-12)                 # same shape as g_all

        K_WN_all = g_all.unsqueeze(1) * Kv_all                         # [O,Nx,W,S]

        z_all     = torch.einsum('bm,omws->bows', x, K_WN_all) + b_all # [B,O,W,S]
        sigma_all = torch.sigmoid(z_all)                               # [B,O,W,S]
        soft_all  = self.act(z_all)                                    # [B,O,W,S]
        # ------------------------------------------------------------------ helper to unpack v
        def _split_p(p_flat, single_output: bool):
            if single_output:                              # shape  (S*Pseg,)
                p = p_flat.view(S, Pseg)                   # [S,Pseg]
                δa, δb, δc, δK = p.split([W, W, W, W*Nx], 1)
                return (δa, δb, δc, δK.view(S, Nx, W))     # [S,W] [S,W] [S,W] [S,Nx,W]
            else:                                          # shape  (O,S*Pseg)
                p = p_flat.view(O, S, Pseg)                # [O,S,Pseg]
                δa, δb, δc, δK = p.split([W, W, W, W*Nx], 2)
                return (δa, δb, δc, δK.view(O, S, Nx, W))  # [O,S,W] … [O,S,Nx,W]
        # ------------------------------------------------------------------ slice required output(s)
        if out_dim is not None:                 # ----- single output -----
            o = out_dim
            a      = a_all[  o].unsqueeze(0)               # [1,W,S]
            b      = b_all[  o].unsqueeze(0)
            c_all[  o].unsqueeze(0)
            Kv     = Kv_all[ o].unsqueeze(0)               # [1,Nx,W,S]
            g_all[  o].unsqueeze(0)
            g_r    = g_by_r[ o].unsqueeze(0)
            K_WN_all[o].unsqueeze(0)
            soft   = soft_all[:,  o].unsqueeze(1)          # [B,1,W,S]
            sigma  = sigma_all[:, o].unsqueeze(1)
            z      = z_all[:,   o].unsqueeze(1)
            δa, δb, δc, δK = _split_p(v, True)             # δ-tensors get a dummy O-dim below
            δa, δb, δc = (t.unsqueeze(0) for t in (δa, δb, δc))
            δK         = δK.unsqueeze(0)                   # [1,S,Nx,W]
        else:                                             # ----- all outputs --------
            a, b, _c      = a_all, b_all, c_all             # [O,W,S]
            Kv, _K_WN     = Kv_all, K_WN_all                # [O,Nx,W,S]
            _g, g_r       = g_all,  g_by_r                  # [O,W,S]
            soft, sigma  = soft_all, sigma_all
            z            = z_all
            δa, δb, δc, δK = _split_p(v, False)            # [O,S,W] … [O,S,Nx,W]
        # ------------------------------------------------------------------ reshape δ-blocks
        δa = δa.permute(0,2,1)               # [O,W,S]
        δb = δb.permute(0,2,1)               # [O,W,S]
        δc = δc.permute(0,2,1)               # [O,W,S]
        # δK already [O,S,Nx,W]  (needed below)

        # ------------------------------------------------------------------ J·v contributions
        Jv  = (soft  * δa).sum((-2,-1))                              # --- δa term
        Jv += (a * sigma * δb).sum((-2,-1))                          # --- δb term

        # --- δc term :  ∂G/∂c = a·σ·(z−b)
        delta_c = (a * sigma * (z - b.unsqueeze(0)) * δc).sum((-2,-1))
        Jv += delta_c

        # --- δK term : uses weight-norm geometry -------------------------------
        # prelims
        xu   = torch.einsum('bm,omws->bows', x, Kv)          # (x·u)       [B,O,W,S]
        dot1 = torch.einsum('bm,osmw->bows', x, δK)          # (x·δk)      [B,O,W,S]
        dot2 = torch.einsum('omws,osmw->ows',  Kv, δK)       # (u·δk)      [O,W,S]
        dot2 = dot2.unsqueeze(0)                             # broadcast B
        δz   = g_r.unsqueeze(0) * (dot1 - xu * dot2)         # [B,O,W,S]

        Jv += (a * sigma * δz).sum((-2,-1))                  # add δK term
        # ------------------------------------------------------------------

        return Jv.squeeze(-1) if out_dim is not None else Jv

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product  (Jᵀ @ v)  for the weight-normalised G_WN_Model.
        Returns a tensor shaped  (O_proc , S*Pseg)  with   Pseg = W*(3 + Nx).

        Parameter order inside every segment:
            a_seg (W) , b_seg (W) , c_seg (W) , K_seg_flat (Nx*W)
        """
        # -------- aliases & cached tensors ----------------------------------
        eps   = 1e-12
        Nx    = self.Nx_size
        S     = cache['S']
        Pseg  = cache['Pseg']               # W*(3+Nx)
        W     = cache['W']
        x     = cache['x']                  # [B, Nx]
        a     = cache['a']                  # [O, W, S]
        b     = cache['b']                  # [O, W, S]
        c     = cache['c']                  # [O, W, S]
        K     = cache['K']                  # [O, Nx, W, S]
        sigma = cache['sigma']              # [B, O, W, S]
        soft  = cache['soft']               # [B, O, W, S]

        B, Otot = sigma.shape[0], sigma.shape[1]

        # -------- weight-norm helpers ---------------------------------------
        r     = K.norm(dim=1) + eps         # [O, W, S]
        Kv    = K / r.unsqueeze(1)          # unit vectors          [O,Nx,W,S]
        g_c   = torch.exp(c)                # scalar gains          [O,W,S]
        g_r   = g_c / r                     # g / r                 [O,W,S]

        # pre-compute (Kv·x) per sample
        dot_x = torch.einsum('bm,omws->bows', x, Kv)        # [B,O,W,S]
        zmb   = g_c.unsqueeze(0) * dot_x                    # (z − b)   [B,O,W,S]

        # -------- slice one output if requested -----------------------------
        if out_dim is not None:
            sl     = slice(out_dim, out_dim + 1)
            O_proc = 1
            v_bO   = v.reshape(B, 1)                        # [B,1]

            a, b, c      = a[sl], b[sl], c[sl]             # add O-dim = 1
            g_r, Kv      = g_r[sl], Kv[sl]
            sigma, soft  = sigma[:, sl], soft[:, sl]
            zmb          = zmb[:,  sl]
        else:
            O_proc = Otot
            v_bO   = v.reshape(B, O_proc)                  # [B,O]

        # -------- helper: v * sigma (broadcast on W,S) -----------------------
        vsigma = v_bO[..., None, None] * sigma             # [B,O,W,S]

        # -------- a-block ----------------------------------------------------
        Ja = (v_bO[..., None, None] * soft).sum(dim=0)     # [O,W,S]

        # -------- b-block ----------------------------------------------------
        Jb = (vsigma * a.unsqueeze(0)).sum(dim=0)          # [O,W,S]

        # -------- c-block  (∂G/∂c = a·σ·(z−b)) -------------------------------
        Jc = (vsigma * zmb * a.unsqueeze(0)).sum(dim=0)    # [O,W,S]

        # -------- K-block ----------------------------------------------------
        #   J_K(o,m,w,s) = a*g_r * Σ_b v σ [ x_m − Kv_m * (Kv·x) ]
        term1 = torch.einsum('bo,bm,bows->omws', v_bO, x, sigma)   # Σ_b v σ x_m
        # Σ_b v σ (Kv·x)
        sum_dot = (vsigma * dot_x).sum(dim=0)                       # [O,W,S]
        term2   = Kv * sum_dot.unsqueeze(1)                         # [O,Nx,W,S]
        JK      = (a * g_r).unsqueeze(1) * (term1 - term2)          # [O,Nx,W,S]

        # -------- pack   (O_proc,S, …) -----------------------------
        Ja = Ja.permute(0, 2, 1).contiguous()                       # [O,S,W]
        Jb = Jb.permute(0, 2, 1).contiguous()
        Jc = Jc.permute(0, 2, 1).contiguous()
        JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W)

        JTv = torch.cat((Ja, Jb, Jc, JK), dim=-1)                   # [O,S,Pseg]
        return JTv.view(O_proc, S*Pseg).to(self.dtype)

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton / LM Hessian block  JᵀJ  for the
        weight-normalised soft-plus model.

        Returns
        -------
        H : torch.Tensor
            shape (O_proc , S*Pseg , S*Pseg) with  Pseg = W*(3+Nx)
        """
        with torch.no_grad():
            # ---------- cached constants & tensors ---------------------------
            eps  = 1e-12
            Nx   = self.Nx_size
            W    = cache['W']                      # seg-width
            S    = cache['S']                      # #segments in this block
            Pseg = cache['Pseg']                   # W*(3+Nx)

            x_flat = cache['x']                    # [B, Nx]
            a_all  = cache['a']                    # [O, W, S]
            b_all  = cache['b']                    # [O, W, S]
            c_all  = cache['c']                    # [O, W, S]
            K_all  = cache['K']                    # [O, Nx, W, S]
            sigma_all = cache['sigma']             # [B, O, W, S]
            soft_all  = cache['soft']              # [B, O, W, S]

            B, O_tot = sigma_all.shape[0], sigma_all.shape[1]

            # ---------- choose outputs ---------------------------------------
            if out_dim is None:
                o_slc  = slice(None)
                O_proc = O_tot
            else:
                o_slc  = slice(out_dim, out_dim + 1)
                O_proc = 1

            a      = a_all[o_slc]                 # [O_proc,W,S]
            b_all[o_slc]
            c      = c_all[o_slc]
            K      = K_all[o_slc]                 # [O_proc,Nx,W,S]
            sigma  = sigma_all[:, o_slc]          # [B,O_proc,W,S]
            soft   = soft_all[:,  o_slc]          # [B,O_proc,W,S]

            # ---------- weight-norm helpers ----------------------------------
            r   = K.norm(dim=1) + eps             # [O_proc,W,S]
            Kv  = K / r.unsqueeze(1)              # unit vectors
            g   = torch.exp(c)                    # [O_proc,W,S]
            g_r = g / r                           # g / r            [O_proc,W,S]

            dot_x = torch.einsum('bm,omws->bows', x_flat, Kv)        # (Kv·x) [B,O,W,S]
            zmb   = g.unsqueeze(0) * dot_x                           # (z−b)  [B,O,W,S]

            # ---------- per-sample Jacobian blocks ---------------------------
            # 1) wrt a :  J_a = soft
            J_a = soft                                           # [B,O,W,S]

            # 2) wrt b :  J_b = a * sigma
            J_b = sigma * a.unsqueeze(0)                         # [B,O,W,S]

            # 3) wrt c :  J_c = a * sigma * (z - b)
            J_c = J_b * zmb                                      # [B,O,W,S]

            # J_K(b,o,m,w,s) = a_ows * g_r_ows * sigma_bows *
            #                  ( x_bm - Kv_omws * (Kv·x)_bows )

            # factor a*g_r*sigma   → shape [B,O,W,S]  (add batch dim)
            factor = (a * g_r).unsqueeze(0) * sigma                    # [B,O,W,S]

            # term in parenthesis  → shape [B,O,Nx,W,S]
            x_expanded      = x_flat.view(B, 1, Nx, 1, 1)              # [B,1,Nx,1,1]
            Kv_expanded     = Kv.unsqueeze(0)                          # [1,O,Nx,W,S]
            dot_x_expanded  = dot_x.unsqueeze(2)                       # [B,O,1,W,S]
            inner           = x_expanded - Kv_expanded * dot_x_expanded

            # final J_K
            J_K = factor.unsqueeze(2) * inner                          # [B,O,Nx,W,S]

            # ---------- reshape & concatenate -------------------------------
            # Move segment dim forward → (B,O,S,…)
            J_a = J_a.permute(0,1,3,2).contiguous()                    # [B,O,S,W]
            J_b = J_b.permute(0,1,3,2).contiguous()
            J_c = J_c.permute(0,1,3,2).contiguous()

            J_K = J_K.permute(0,1,4,2,3).contiguous()                  # [B,O,S,Nx,W]
            J_K = J_K.view(B, O_proc, S, Nx*W)                         # flatten (Nx,W)

            # concat on last dim → (B,O,S,Pseg)  with Pseg=W*(3+Nx)
            J_seg  = torch.cat([J_a, J_b, J_c, J_K], dim=-1)

            # flatten segments → (B,O,S*Pseg)
            J_flat = J_seg.view(B, O_proc, S*Pseg)

            # ---------- accumulate H = Σ_b JᵀJ (optionally weighted) ----------
            w = cache.get('sample_weights')        # None | [B] | [B,O]
            if w is None:
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)           # [O_proc,P,P]
            else:
                if w.ndim == 1:                   # [B]
                    w = w[:, None]                # → [B,1]
                if out_dim is not None:
                    w = w[..., o_slc]             # keep requested output
                H = torch.einsum('by,byi,byj->yij', w, J_flat, J_flat)

            return H.to(self.dtype)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian JᵀJ for the
        weight-normalised G_WN_Model.

        Returns
        -------
        diag : torch.Tensor
            (O_proc , S*Pseg)   with  Pseg = W*(3 + Nx)
        """
        # ---------------------------------------------------------------- constants
        eps   = 1e-12
        Nx    = self.Nx_size
        S     = cache['S']
        W     = cache['W']
        Pseg  = cache['Pseg']                         # W*(3+Nx)

        a     = cache['a']                            # [O,W,S]
        b     = cache['b']                            # [O,W,S] (needed only for slice logic)
        c     = cache['c']                            # [O,W,S]
        K     = cache['K']                            # [O,Nx,W,S]

        sigma = cache['sigma']                        # [B,O,W,S]
        soft  = cache['soft']                         # [B,O,W,S]
        x     = cache['x']                            # [B,Nx]
        w     = cache.get('sample_weights')           # None | [B] | [B,O]

        B, Otot = sigma.shape[0], sigma.shape[1]

        # ---------------------------------------------------- select outputs ------
        if out_dim is not None:            # single output
            o_slc = slice(out_dim, out_dim + 1)
            a, b, c, K = (t[o_slc] for t in (a, b, c, K))
            sigma = sigma[:, o_slc]                   # [B,1,W,S]
            soft  = soft[:,  o_slc]
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                w = w[..., o_slc]                     # [B,1]
            Oproc = 1
        else:
            Oproc = Otot
            o_slc = slice(None)

        # ---------------------------------------------------- weighting helpers ---
        if w is None:
            w_bO = torch.ones((B, Oproc),
                            device=sigma.device, dtype=sigma.dtype)
        elif w.ndim == 1:                             # [B]
            w_bO = w[:, None]
        else:                                         # [B,O]
            w_bO = w

        def _wsq(t):
            sq = t**2
            sq = sq * w_bO[..., None, None]           # broadcast to [B,O,W,S]
            return sq.sum(dim=0)                      # -> [O,W,S]

        # ---------------------------------------------------- WN helpers ----------
        r   = K.norm(dim=1) + eps                    # [O,W,S]
        Kv  = K / r.unsqueeze(1)                     # unit vectors
        g   = torch.exp(c)                           # [O,W,S]
        g_r = g / r                                  # [O,W,S]

        dot_x = torch.einsum('bm,omws->bows', x, Kv)  # [B,O,W,S]

        # ---------------------------------------------------- (1) a-block ---------
        # J_a = soft
        diag_a = _wsq(soft)                          # [O,W,S]

        # ---------------------------------------------------- (2) b-block ---------
        # J_b = a * sigma
        diag_b = _wsq(a.unsqueeze(0) * sigma)        # [O,W,S]

        # ---------------------------------------------------- (3) c-block ---------
        # J_c = a * sigma * (z − b) ,  and  z − b = g * (Kv·x)
        zmb   = g.unsqueeze(0) * dot_x               # [B,O,W,S]
        diag_c = _wsq(a.unsqueeze(0) * sigma * zmb)  # [O,W,S]

        # ---------------------------------------------------- (4) K-block ---------
        # J_K(b,o,m,w,s) = a*g_r*sigma * ( x_bm − Kv_omws * (Kv·x)_bows )
        factor_sq = ((a * g_r).unsqueeze(0) * sigma)**2      # [B,O,W,S]
        delta     = (x.view(B, 1, Nx, 1, 1)                  # x_bm
                    - Kv.unsqueeze(0) * dot_x.unsqueeze(2)) # [B,O,Nx,W,S]
        delta_sq  = delta**2                                 # [B,O,Nx,W,S]

        if w_bO is not None:
            factor_sq = factor_sq * w_bO[..., None, None]    # weight

        diag_K = torch.einsum('bows,bomws->omws', factor_sq, delta_sq)  # [O,Nx,W,S]

        # ---------------------------------------------------- pack & return -------
        diag_a = diag_a.permute(0, 2, 1).contiguous()         # [O,S,W]
        diag_b = diag_b.permute(0, 2, 1).contiguous()
        diag_c = diag_c.permute(0, 2, 1).contiguous()
        diag_K = diag_K.permute(0, 3, 1, 2).contiguous()      # [O,S,Nx,W]
        diag_K = diag_K.view(Oproc, S, Nx*W)

        diag = torch.cat((diag_a, diag_b, diag_c, diag_K), dim=-1)  # [O,S,Pseg]
        return diag.view(Oproc, S*Pseg).to(self.dtype)

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        x_flat = cache['x']          # (B, Nx)
        a      = cache['a']          # (O, W, S)
        b      = cache['b']          # (O, W, S)
        c      = cache['c']          # (O, W, S)
        K      = cache['K']          # (O, Nx, W, S)
        K_WN   = cache['K_WN']       # (O, Nx, W, S)
        sigma  = cache['sigma']      # (B, O, W, S)
        soft   = cache['soft']       # (B, O, W, S)

        B, Nx        = x_flat.shape
        O, W, S      = a.shape
        Pseg         = W * (3 + self.Nx_size)   # a,b,c + Nx‐vector K
        Ptot         = S * Pseg

        # ---- dG/da -----------------------------------------------------------
        dG_da = soft                                         # (B,O,W,S)

        # ---- dG/db -----------------------------------------------------------
        dG_db = sigma * a.unsqueeze(0)                       # (B,O,W,S)

        # ---- dG/dc -----------------------------------------------------------
        z       = torch.einsum('bm,omws->bows', x_flat, K_WN) + b  # (B,O,W,S)
        dG_dc   = dG_db * (z - b)                             # (B,O,W,S)

        # ---- dG/dK -----------------------------------------------------------
        Knorm  = K.norm(dim=1) + 1e-12                       # (O,W,S)
        Kv     = K / Knorm.unsqueeze(1)                      # (O,Nx,W,S)
        alpha  = torch.exp(c) / Knorm                        # (O,W,S)

        dot_x_v = torch.einsum('bm,omws->bows', x_flat, Kv)   # (B,O,W,S)
        delta   = x_flat[:, None, :, None, None] - dot_x_v[:, :, None, :, :] * Kv[None]
        # delta: (B,O,Nx,W,S)

        dG_dK = (dG_db * alpha.unsqueeze(0)).unsqueeze(2) * delta  # (B,O,Nx,W,S)
        dG_dK = dG_dK.reshape(B, O, Nx * W, S)                     # (B,O,Nx*W,S)

        # ---- stack blocks, permute, flatten ----------------------------------
        dG_block = torch.cat([dG_da, dG_db, dG_dc, dG_dK], dim=2)  # (B,O,Pseg,S)
        J_full   = dG_block.permute(0, 1, 3, 2)                    # (B,O,S,Pseg)
        J_full   = J_full.reshape(B, O, Ptot).contiguous()         # (B,O,P)

        # ---- optional output selection ---------------------------------------
        if out_dim is not None:
            return J_full[:, out_dim]                   # (B,P)
        return J_full                                              # (B,O,P)

# ========================== EDITED TO HERE ==================================================

    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian of the input-gradient map in **OSTP** order.

        Parameters
        ----------
        cache : dict
            Produced by ``build_cache``.
        out_dim : int | None
            * None  -> shape ``(B, O, Nx, P)``
            * int   -> shape ``(B, Nx, P)`` for the selected output.
        """
        with torch.no_grad():
            eps = 1e-12
            Nx = self.Nx_size
            W = cache['W']
            S = cache['S']
            Pseg = cache['Pseg']
            O_total = cache['O']

            a_all = cache['a']            # [O, W, S]
            c_all = cache['c']            # [O, W, S]
            K_all = cache['K']            # [O, Nx, W, S]
            K_WN_all = cache['K_WN']      # [O, Nx, W, S]
            sigma_all = cache['sigma']    # [B, O, W, S]
            x = cache['x']                # [B, Nx]
            B = x.size(0)

            if out_dim is not None:
                o_slice = slice(int(out_dim), int(out_dim) + 1)
                O_proc = 1
            else:
                o_slice = slice(None)
                O_proc = O_total

            a = a_all[o_slice]                # [O_proc, W, S]
            c = c_all[o_slice]                # [O_proc, W, S]
            K = K_all[o_slice]                # [O_proc, Nx, W, S]
            p = K_WN_all[o_slice]             # [O_proc, Nx, W, S]
            sigma = sigma_all[:, o_slice]     # [B, O_proc, W, S]
            logp = sigma * (1.0 - sigma)      # [B, O_proc, W, S]

            r = K.norm(dim=1) + eps                       # [O_proc, W, S]
            u = K / r.unsqueeze(1)                        # [O_proc, Nx, W, S]
            alpha = torch.exp(c) / r                      # [O_proc, W, S]
            z_minus_b = torch.einsum('bm,omws->bows', x, p)   # [B, O_proc, W, S]
            x_perp = x.view(B, 1, Nx, 1, 1) - u.unsqueeze(0) * torch.einsum('bm,omws->bows', x, u).unsqueeze(2)

            # d(∇f)/da = sigma * p
            J_grad_a = p.unsqueeze(0) * sigma.unsqueeze(2)  # [B, O, Nx, W, S]

            # d(∇f)/db = a * sigma' * p
            J_grad_b = p.unsqueeze(0) * a.unsqueeze(0).unsqueeze(2) * logp.unsqueeze(2)

            # d(∇f)/dc = a * (sigma + sigma' * (z - b)) * p
            dc_factor = a.unsqueeze(0) * (sigma + logp * z_minus_b)   # [B, O, W, S]
            J_grad_c = p.unsqueeze(0) * dc_factor.unsqueeze(2)

            # d(∇f)/dK = a * alpha * [ sigma * (I - u u^T) + sigma' * p ⊗ x_perp ]
            eye_nx = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx, 1, 1)
            projector = eye_nx - (u.unsqueeze(2) * u.unsqueeze(1)).unsqueeze(0)   # [1, O, Nx, Nx, W, S]
            prefactor = (a * alpha).unsqueeze(0).unsqueeze(2).unsqueeze(3)         # [1, O, 1, 1, W, S]

            J_grad_K_t1 = prefactor * sigma.unsqueeze(2).unsqueeze(3) * projector
            J_grad_K_t2 = (
                prefactor
                * logp.unsqueeze(2).unsqueeze(3)
                * p.unsqueeze(0).unsqueeze(3)
                * x_perp.unsqueeze(2)
            )
            J_grad_K = J_grad_K_t1 + J_grad_K_t2            # [B, O, Nx_grad, Nx_param, W, S]

            # Pack in OSTP order: [segment][a | b | c | K_flat]
            J_grad_a = J_grad_a.permute(0, 1, 2, 4, 3).contiguous()  # [B, O, Nx, S, W]
            J_grad_b = J_grad_b.permute(0, 1, 2, 4, 3).contiguous()  # [B, O, Nx, S, W]
            J_grad_c = J_grad_c.permute(0, 1, 2, 4, 3).contiguous()  # [B, O, Nx, S, W]
            J_grad_K = (
                J_grad_K.permute(0, 1, 2, 5, 3, 4)
                .contiguous()
                .view(B, O_proc, Nx, S, Nx * W)
            )  # [B, O, Nx, S, NxW]

            J_seg = torch.cat([J_grad_a, J_grad_b, J_grad_c, J_grad_K], dim=-1)  # [B, O, Nx, S, Pseg]
            J_flat = J_seg.view(B, O_proc, Nx, S * Pseg).to(self.dtype)

            if out_dim is not None:
                return J_flat[:, 0]
            return J_flat

    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the input-gradient map.
        """
        with torch.no_grad():
            J = self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
            if out_dim is not None:
                return torch.einsum('bnp,p->bn', J, v).to(self.dtype)
            return torch.einsum('bonp,op->bon', J, v).to(self.dtype)

    def grad_analytic_jvp_from_cache_unedited(self, cache, v, out_dim=None):
        # Legacy alias retained while the old code path is phased out.
        return self.grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def grad_analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product for the input-gradient map.
        """
        with torch.no_grad():
            J = self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
            if out_dim is not None:
                v_t = v.reshape(J.shape[0], J.shape[1])     # [B, Nx]
                return torch.einsum('bnp,bn->p', J, v_t).unsqueeze(0).to(self.dtype)

            v_t = v.reshape(J.shape[0], J.shape[1], J.shape[2])   # [B, O, Nx]
            return torch.einsum('bonp,bon->op', J, v_t).to(self.dtype)

    def grad_analytic_vjp_from_cache_unedited(self, cache, v, out_dim=None):
        # Legacy alias retained while the old code path is phased out.
        return self.grad_analytic_vjp_from_cache(cache, v, out_dim=out_dim)

    def grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Gauss-Newton / LM Hessian block for the input-gradient map.
        """
        with torch.no_grad():
            J = self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
            B = cache['x'].shape[0]
            Nx = self.Nx_size
            O_total = cache['O']

            if out_dim is not None:
                o_slice = slice(int(out_dim), int(out_dim) + 1)
                O_proc = 1
                J = J.unsqueeze(1)    # [B, 1, Nx, P]
            else:
                o_slice = slice(None)
                O_proc = O_total

            sw = cache.get('sample_weights', None)
            if sw is None:
                H = torch.einsum('boni,bonj->oij', J, J)
            else:
                w = torch.as_tensor(sw, device=J.device, dtype=J.dtype)
                if w.ndim == 1:  # [B]
                    w_eff = w[:, None, None].expand(B, O_proc, Nx)
                elif w.ndim == 2 and w.size(1) == O_total:  # [B, O_total]
                    w_eff = w[:, o_slice, None].expand(B, O_proc, Nx)
                elif w.ndim == 2 and w.size(1) == Nx:  # [B, Nx]
                    w_eff = w[:, None, :].expand(B, O_proc, Nx)
                elif w.ndim == 3 and w.size(1) == O_total and w.size(2) == Nx:  # [B, O_total, Nx]
                    w_eff = w[:, o_slice, :]
                else:
                    w_eff = w
                H = torch.einsum('bon,boni,bonj->oij', w_eff, J, J)

            return H.to(self.dtype)

    def grad_analytic_Hessian_from_cache_unedited(self, cache, out_dim=None):
        # Legacy alias retained while the old code path is phased out.
        return self.grad_analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian for the input-gradient map.
        """
        with torch.no_grad():
            J = self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
            B = cache['x'].shape[0]
            Nx = self.Nx_size
            O_total = cache['O']

            if out_dim is not None:
                o_slice = slice(int(out_dim), int(out_dim) + 1)
                O_proc = 1
                J = J.unsqueeze(1)    # [B, 1, Nx, P]
            else:
                o_slice = slice(None)
                O_proc = O_total

            sw = cache.get('sample_weights', None)
            if sw is None:
                diag = torch.einsum('bonp,bonp->op', J, J)
            else:
                w = torch.as_tensor(sw, device=J.device, dtype=J.dtype)
                if w.ndim == 1:  # [B]
                    w_eff = w[:, None, None].expand(B, O_proc, Nx)
                elif w.ndim == 2 and w.size(1) == O_total:  # [B, O_total]
                    w_eff = w[:, o_slice, None].expand(B, O_proc, Nx)
                elif w.ndim == 2 and w.size(1) == Nx:  # [B, Nx]
                    w_eff = w[:, None, :].expand(B, O_proc, Nx)
                elif w.ndim == 3 and w.size(1) == O_total and w.size(2) == Nx:  # [B, O_total, Nx]
                    w_eff = w[:, o_slice, :]
                else:
                    w_eff = w
                diag = torch.einsum('bon,bonp->op', w_eff, J.square())

            return diag.to(self.dtype)

    def analytic_jacobian_from_cache_unedited(self, cache, out_dim=None):
        # Legacy alias retained while the old code path is phased out.
        return self.analytic_jacobian_from_cache(cache, out_dim=out_dim)

# ========================== NEW ==================================================

    @torch.no_grad()
    def add_to_NormEqAccum_a(self, x: torch.Tensor, y: torch.Tensor,
                    STS: torch.Tensor, STy: torch.Tensor) -> None:
        """
        Accumulate SᵀS and Sᵀy for the linear 'a' layer on the current batch.

        Parameters
        ----------
        x, y : tensors from the dataloader  (B,Nx)  (B,Nout)
        STS  : in-place buffer (Nout,P,P)
        STy  : in-place buffer (Nout,P,1)
        """
        # design matrix S  (same code as in forward, but no grad)
        a_p, b_p, c_p, K_p = self.get_parameters()
        torch.stack(a_p, dim=-1).reshape(self.Nout_size, -1)   # (O,P)
        b = torch.stack(b_p, dim=-1).reshape(self.Nout_size, -1)
        c = torch.stack(c_p, dim=-1).reshape(self.Nout_size, -1)
        K = torch.stack(K_p, dim=-1).reshape(self.Nout_size, self.Nx_size, -1)

        Kv   = K / (K.norm(dim=1, keepdim=True)+1e-12)
        g_c  = torch.exp(c)
        K_WN = g_c[:, None, :] * Kv

        z = torch.einsum('...m,omw->...ow', x, K_WN) + b
        S = torch.nn.functional.softplus(z)              # (B,O,P)

        # accumulate
        STS += torch.einsum('bop,boq->opq', S, S)
        STy += torch.einsum('bop,bor->opr', S, y.unsqueeze(-1))   # any letter works
