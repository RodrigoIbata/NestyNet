# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from ..constants import invsqrt2pi
from .base import Segmented_Base_Model
from .builder import register


@register
class P_Time_Model(Segmented_Base_Model):
    _flag_overrides = dict(K_Hermitian=True, time_conditioned=True)

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width,
                 time_basis_dim=2, t_center=0.0, t_scale=1.0, diag_softplus_eps=1e-9, init_slope_scale=0.0):
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=seg_width)
        assert Nout_size == 1
        self.T = int(time_basis_dim); self.t_center = float(t_center); self.t_scale = float(t_scale)
        self.invsqrt2pi = invsqrt2pi; self.eps_diag = float(diag_softplus_eps)
        if self.T > 1: self.enable_time_basis(self.T, slope_scale=float(init_slope_scale), expand_c=False)

        Nx = self.Nx_size
        self.register_buffer("tri", torch.tril_indices(Nx, Nx, 0, device=self.device))
        self.register_buffer("_diag_idx", torch.arange(Nx, dtype=torch.long, device=self.device))

        self.Lt = (Nx*(Nx+1))//2

        self.time_conditioned = True
        self.requires_full_mixture = True   # to preserve per‑t normalization

    def _require_full_mixture_segments(self, segments, *, device):
        seg_t = self._normalize_segments(segments, device=device).reshape(-1)
        S_tot = self.num_segments
        expected = torch.arange(S_tot, device=device, dtype=torch.long)
        seg_sorted = torch.sort(seg_t).values
        if seg_t.numel() != S_tot or not torch.equal(seg_sorted, expected):
            raise RuntimeError(
                "P_Time_Model requires all segments active exactly once "
                "(a full permutation of 0..num_segments-1) to preserve p(x|t) normalization."
            )
        return seg_t

    def build_cache(self, data, segments):
        # Parse (x, t, y[, y_sigma])
        if isinstance(data, (tuple, list)):
            if len(data) == 3:
                x, t, y = data; y_sigma = None
            elif len(data) >= 4:
                x, t, y, y_sigma = data[0], data[1], data[2], data[3]
            else:
                raise ValueError("data must be (x,t,y) or (x,t,y,y_sigma)")
        else:
            raise TypeError("data must be a tuple/list")

        device, dtype = x.device, x.dtype
        B, Nx = x.shape
        seg_t = self._require_full_mixture_segments(segments, device=device)
        S = seg_t.numel()

        # Per-segment sizes
        Lt   = (Nx * (Nx + 1)) // 2
        T    = int(getattr(self, "T", 1))
        Pseg = T * (1 + Nx + Lt)
        tri  = torch.tril_indices(Nx, Nx, offset=0, device=device)

        # Time features
        phi = self._phi(t).to(dtype=dtype)                      # [B,T]

        # ----- parameters (restricted to 'segments'), but compute softmax globally
        a_list, b_list, c_list, K_list = self.get_parameters()  # lists over all S_tot segments

        # a-coeffs → global softmax over all segments, then gather the active ones
        a_coef_all = torch.stack([ap.view(T) for ap in a_list], dim=0)     # [S_tot, T]
        logits_all = torch.einsum('bt,st->bs', phi, a_coef_all)            # [B, S_tot]
        alpha_all  = torch.softmax(logits_all, dim=1)                      # [B, S_tot]
        alpha      = alpha_all.index_select(1, seg_t).contiguous()         # [B, S]

        # b, K coefficients → select active segments, then evaluate at t
        b_coef_all = torch.stack([bp.view(Nx, T) for bp in b_list], dim=0)     # [S_tot, Nx, T]
        k_coef_all = torch.stack([kp.view(Lt, T) for kp in K_list], dim=0)     # [S_tot, Lt, T]
        b_coef     = b_coef_all.index_select(0, seg_t)                         # [S, Nx, T]
        k_coef     = k_coef_all.index_select(0, seg_t)                         # [S, Lt, T]

        b_t  = torch.einsum('bt,snt->bsn', phi, b_coef)                        # [B, S, Nx]
        K_t  = torch.einsum('bt,slt->bsl', phi, k_coef)                        # [B, S, Lt]

        # Build A_raw (lower-tri), then make diag(A) positive with Softplus
        A_raw = torch.zeros(B, S, Nx, Nx, dtype=dtype, device=device)
        A_raw[:, :, tri[0], tri[1]] = K_t                                      # fill lower-tri entries

        idx = torch.arange(Nx, device=device)
        Adiag_raw = A_raw[:, :, idx, idx]                                      # [B,S,Nx]
        Adiag     = torch.nn.functional.softplus(Adiag_raw) + self.eps_diag    # [B,S,Nx]
        A = A_raw.clone()
        A[:, :, idx, idx] = Adiag

        # Ω = A Aᵀ ; normalisation via ∏ diag(A)  (exact for triangular)
        Omega = torch.einsum('bsik,bsjk->bsij', A, A)                           # [B,S,Nx,Nx]
        normal = (self.invsqrt2pi ** Nx) * Adiag.prod(dim=-1)                   # [B,S]

        # Forward pieces (only active segments contribute to f)
        xb   = x[:, None, :] - b_t                                              # [B,S,Nx]
        Sxb  = torch.einsum('bsij,bsj->bsi', Omega, xb)                         # [B,S,Nx]
        quad = (xb * Sxb).sum(dim=-1)                                           # [B,S]
        G    = normal * torch.exp(-0.5 * quad)                                  # [B,S]
        f    = (alpha * G).sum(dim=1, keepdim=True).contiguous()                # [B,1]

        # A^{-T} via triangular solve (batched, more stable than inverse)
        eye    = torch.eye(Nx, dtype=dtype, device=device).expand(B, S, Nx, Nx)
        A_inv  = torch.linalg.solve_triangular(A, eye, upper=False)             # [B,S,Nx,Nx]
        A_inv_T = A_inv.transpose(-1, -2).contiguous()

        # Chain rule for diagonal K→A map: dA_diag/dK_diag = sigmoid(Adiag_raw)
        sig_diag = torch.sigmoid(Adiag_raw)                                     # [B,S,Nx]
        diag_mask = (tri[0] == tri[1])                                          # [Lt]
        lt_diag_idx = torch.nonzero(diag_mask, as_tuple=False).squeeze(-1)      # [Nd]
        # Build per-(B,S) chain over the Lt entries
        dA_dK_lt = torch.ones(B, S, Lt, dtype=dtype, device=device)
        if lt_diag_idx.numel() > 0:
            # Map diag positions in Lt back to the corresponding i=index on Nx
            diag_i = tri[0][lt_diag_idx]                                        # [Nd]
            dA_dK_lt[:, :, lt_diag_idx] = sig_diag[:, :, diag_i]                # broadcast on i

        O = 1  # single-output PDF

        cache = {
            'SegmentedModel': True,
            'time_conditioned': True,
            'Nx': Nx, 'S': S, 'T': T, 'Pseg': Pseg, 'O': O,
            'Lt': Lt, 'tri': tri,
            'x': x.contiguous(),
            'y': y.contiguous(),
            'phi': phi.contiguous(),                 # [B,T]
            'alpha': alpha.contiguous(),             # [B,S]
            'b': b_t.contiguous(),                   # [B,S,Nx]
            'A': A.contiguous(),                     # [B,S,Nx,Nx]
            'A_inv_T': A_inv_T,                      # [B,S,Nx,Nx]
            'Omega': Omega.contiguous(),             # [B,S,Nx,Nx]
            'G': G.contiguous(),                     # [B,S]
            'f': f,                                  # [B,1]
            'xb': xb.contiguous(),                   # [B,S,Nx]
            'Sxb': Sxb.contiguous(),                 # [B,S,Nx]
            'dA_dK_lt': dA_dK_lt.contiguous(),       # [B,S,Lt]   (diag chain; 1 for off-diag)
        }

        # Optional observational uncertainties -> target_sigma & sample_weights
        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=device, dtype=dtype)
            if sig.ndim == 0:      sig = sig.expand(B, O)
            elif sig.ndim == 1:    sig = sig.unsqueeze(-1).expand(B, O)
            elif sig.ndim >= 3:    sig = torch.sqrt((sig*sig).mean(dim=tuple(range(2, sig.ndim))))
            eps = torch.finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache['target_sigma']   = sig.contiguous()
            cache['sample_weights'] = (1.0 / (sig * sig)).contiguous()

        return cache

    def _phi(self, t):
        t = torch.as_tensor(t, device=self.device, dtype=self.dtype).reshape(-1,1)
        tau = (t - self.t_center)/max(self.t_scale, 1e-12)
        if self.T == 1: return torch.ones(t.size(0), 1, device=self.device, dtype=self.dtype)
        p = torch.arange(self.T, device=self.device, dtype=self.dtype).view(1,-1)
        return tau**p

    def forward(self, x, t):
        B, Nx, S, T = x.shape[0], self.Nx_size, self.num_segments, self.T
        phi = self._phi(t)                                              # [B,T]
        a_p, b_p, _, K_p = self.get_parameters()
        aC = torch.stack([ap.view(T)        for ap in a_p], dim=0)      # [S,T]
        bC = torch.stack([bp.view(Nx,T)     for bp in b_p], dim=0)      # [S,Nx,T]
        KC = torch.stack([kp.view(self.Lt,T) for kp in K_p], dim=0)     # [S,Lt,T]

        logits = torch.einsum('bt,st->bs', phi, aC)                     # [B,S]
        alpha  = torch.softmax(logits, dim=1)                           # [B,S]
        b_t    = torch.einsum('bt,snt->bsn', phi, bC)                   # [B,S,Nx]
        K_t    = torch.einsum('bt,slt->bsl', phi, KC)                   # [B,S,Lt]

        A = torch.zeros(B,S,Nx,Nx, dtype=self.dtype, device=self.device)
        A[:,:,self.tri[0],self.tri[1]] = K_t
        Ad = A[:,:,self._diag_idx,self._diag_idx]
        Ad = torch.nn.functional.softplus(Ad) + self.eps_diag
        A[:,:,self._diag_idx,self._diag_idx] = Ad

        Omega = torch.einsum('bsik,bsjk->bsij', A, A)                   # [B,S,Nx,Nx]
        norm  = (self.invsqrt2pi**Nx) * Ad.prod(dim=-1)                 # [B,S]

        xb  = x[:,None,:] - b_t                                         # [B,S,Nx]
        Sxb = torch.einsum('bsij,bsj->bsi', Omega, xb)                  # [B,S,Nx]
        act = torch.exp(-0.5 * (xb*Sxb).sum(-1))                        # [B,S]
        f   = (norm*alpha*act).sum(dim=1)                               # [B]
        return f.unsqueeze(-1)

    # ------------------------------------------------------------------
    # Derivatives methods:
    # ------------------------------------------------------------------

    # First derivative wrt inputs: ∂f/∂x  [B,O,Nx]
    def grad(self, x, t):
        with torch.no_grad():
            B, Nx, S, T = x.shape[0], self.Nx_size, self.num_segments, self.T
            phi = self._phi(t)
            a_p, b_p, _, K_p = self.get_parameters()
            aC = torch.stack([ap.view(T)        for ap in a_p], dim=0)
            bC = torch.stack([bp.view(Nx,T)     for bp in b_p], dim=0)
            KC = torch.stack([kp.view(self.Lt,T) for kp in K_p], dim=0)

            logits = torch.einsum('bt,st->bs', phi, aC)
            alpha  = torch.softmax(logits, dim=1)
            b_t    = torch.einsum('bt,snt->bsn', phi, bC)
            K_t    = torch.einsum('bt,slt->bsl', phi, KC)

            A = torch.zeros(B,S,Nx,Nx, dtype=self.dtype, device=self.device)
            A[:,:,self.tri[0],self.tri[1]] = K_t
            Ad = torch.nn.functional.softplus(A[:,:,self._diag_idx,self._diag_idx]) + self.eps_diag
            A[:,:,self._diag_idx,self._diag_idx] = Ad
            Omega = torch.einsum('bsik,bsjk->bsij', A, A)
            norm  = (self.invsqrt2pi**Nx) * Ad.prod(dim=-1)

            xb  = x[:,None,:] - b_t
            Sxb = torch.einsum('bsij,bsj->bsi', Omega, xb)
            act = torch.exp(-0.5 * (xb*Sxb).sum(-1))
            w   = norm*alpha*act
            g   = -torch.einsum('bs,bsn->bn', w, Sxb)
            return g.unsqueeze(1)

    # Second derivative wrt inputs (input Hessian): ∂²f/∂x²  [B,O,Nx,Nx]
    def grad_grad(self, x, t):
        with torch.no_grad():
            B, Nx, S, T = x.shape[0], self.Nx_size, self.num_segments, self.T
            phi = self._phi(t)
            a_p, b_p, c_p, K_p = self.get_parameters()
            a_coef = torch.stack([ap.view(T) for ap in a_p], dim=0)          # [S,T]
            b_coef = torch.stack([bp.view(Nx,T) for bp in b_p], dim=0)       # [S,Nx,T]
            K_coef = torch.stack([kp.view(self.Lt,T) for kp in K_p], dim=0)  # [S,Lt,T]

            logits = torch.einsum('bt,st->bs', phi, a_coef)                   # [B,S]
            alpha  = torch.softmax(logits, dim=1)                             # [B,S]
            b_t    = torch.einsum('bt,snt->bsn', phi, b_coef)                 # [B,S,Nx]
            K_t    = torch.einsum('bt,slt->bsl', phi, K_coef)                 # [B,S,Lt]

            A = torch.zeros(B, S, Nx, Nx, dtype=self.dtype, device=self.device)
            A[:, :, self.tri[0], self.tri[1]] = K_t
            idx = torch.arange(Nx, device=self.device)
            Adiag_raw = A[:, :, idx, idx]
            Adiag = torch.nn.functional.softplus(Adiag_raw) + self.eps_diag
            A[:, :, idx, idx] = Adiag

            Omega = torch.einsum('bsik,bsjk->bsij', A, A)                     # [B,S,Nx,Nx]
            diagA = Adiag.prod(dim=-1)                                        # [B,S]
            norm  = (self.invsqrt2pi**Nx) * diagA                             # [B,S]

            xb  = x[:, None, :] - b_t                                         # [B,S,Nx]
            Sxb = torch.einsum('bsij,bsj->bsi', Omega, xb)                    # [B,S,Nx]
            act = torch.exp(-0.5 * (xb*Sxb).sum(-1))                          # [B,S]

            w = norm * alpha * act                                            # [B,S]
            H_rank1 = torch.einsum('bs,bsi,bsj->bij', w, Sxb, Sxb)            # [B,Nx,Nx]
            H_iso   = torch.einsum('bs,bsij->bij', w, Omega)                  # [B,Nx,Nx]
            H = H_rank1 - H_iso
            H = 0.5*(H + H.transpose(-1, -2))
            return H.unsqueeze(1)

    # ------------------------------------------------------------------
    # Parameter Jacobians (selected segments):
    # ------------------------------------------------------------------

    # Param-Jacobian J_{f,θ} for chosen segments (f‑semantics), packed OSTP  [B,O,S*Pseg]
    def analytic_jacobian(self, x, t, segments=None):
        with torch.no_grad():
            device, dtype = x.device, x.dtype
            B, Nx = x.shape
            if segments is None:
                segments = torch.arange(self.num_segments, device=self.device, dtype=torch.long)
            seg_t = self._require_full_mixture_segments(segments, device=device)

            # sizes / indices
            Lt   = (Nx*(Nx+1))//2
            tri  = torch.tril_indices(Nx, Nx, 0, device=device)
            T    = int(getattr(self, "T", 1))
            T * (1 + Nx + Lt)

            # time features
            phi = self._phi(t).to(device=device, dtype=dtype)            # [B,T]

            # ----- parameters (compute α globally; then slice active segments) -----
            a_list, b_list, c_list, K_list = self.get_parameters()       # lists over S_tot
            S     = seg_t.numel()

            a_coef_all = torch.stack([ap.view(T)      for ap in a_list], dim=0)     # [S_tot,T]
            b_coef_all = torch.stack([bp.view(Nx, T)  for bp in b_list], dim=0)     # [S_tot,Nx,T]
            k_coef_all = torch.stack([kp.view(Lt, T)  for kp in K_list], dim=0)     # [S_tot,Lt,T]

            logits_all = torch.einsum('bt,st->bs', phi, a_coef_all)                 # [B,S_tot]
            alpha_all  = torch.softmax(logits_all, dim=1)                           # [B,S_tot]
            alpha      = alpha_all.index_select(1, seg_t)                           # [B,S]

            b_coef = b_coef_all.index_select(0, seg_t)                              # [S,Nx,T]
            k_coef = k_coef_all.index_select(0, seg_t)                              # [S,Lt,T]

            # evaluate coefficients at time t
            b_t = torch.einsum('bt,snt->bsn', phi, b_coef)                          # [B,S,Nx]
            K_t = torch.einsum('bt,slt->bsl', phi, k_coef)                          # [B,S,Lt]

            # A build (lower-tri) + Softplus on the diagonal
            A_raw = torch.zeros(B, S, Nx, Nx, dtype=dtype, device=device)
            A_raw[:, :, tri[0], tri[1]] = K_t

            idx = torch.arange(Nx, device=device)
            Adiag_raw = A_raw[:, :, idx, idx]                                       # [B,S,Nx]
            Adiag     = torch.nn.functional.softplus(Adiag_raw) + self.eps_diag
            A = A_raw.clone()
            A[:, :, idx, idx] = Adiag

            # Ω, normalisation, forward pieces
            Omega  = torch.einsum('bsik,bsjk->bsij', A, A)                          # [B,S,Nx,Nx]
            normal = (self.invsqrt2pi ** Nx) * Adiag.prod(dim=-1)                   # [B,S]

            xb   = x[:, None, :] - b_t                                              # [B,S,Nx]
            Sxb  = torch.einsum('bsij,bsj->bsi', Omega, xb)                         # [B,S,Nx]
            quad = (xb * Sxb).sum(dim=-1)                                           # [B,S]
            G    = normal * torch.exp(-0.5 * quad)                                  # [B,S]
            f    = (alpha * G).sum(dim=1, keepdim=True)                             # [B,1]

            # base partials (no time expansion yet)
            da_base = alpha * (G - f)                                               # [B,S]
            db_base = (alpha * G).unsqueeze(-1) * Sxb                                # [B,S,Nx]

            # A^{-T} (batched)
            I      = torch.eye(Nx, dtype=dtype, device=device).expand(B, S, Nx, Nx)
            A_inv  = torch.linalg.solve_triangular(A, I, upper=False)               # [B,S,Nx,Nx]
            A_invT = A_inv.transpose(-1, -2).contiguous()

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                             # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)              # [B,S,Nx,Nx]
            dK_full = (alpha * G).view(B, S, 1, 1) * Tmat                            # [B,S,Nx,Nx]
            dK_lt   = dK_full[:, :, tri[0], tri[1]]                                  # [B,S,Lt]

            # chain for diag(K)->diag(A)=softplus(..)
            sig_diag = torch.sigmoid(Adiag_raw)                                     # [B,S,Nx]
            lt_mask  = (tri[0] == tri[1])                                           # [Lt]
            dA_dK_lt = torch.ones(B, S, Lt, dtype=dtype, device=device)
            if lt_mask.any():
                lt_diag_idx = torch.nonzero(lt_mask, as_tuple=False).squeeze(-1)    # [Nd]
                diag_i      = tri[0][lt_diag_idx]                                   # [Nd]
                dA_dK_lt[:, :, lt_diag_idx] = sig_diag[:, :, diag_i]
            dK_lt = dK_lt * dA_dK_lt                                                # [B,S,Lt]

            # time expansion: multiply each block by φ_r(t)
            dG_da_t = torch.einsum('bs,br->b s r', da_base, phi)                    # [B,S,T]
            dG_db_t = torch.einsum('bsn,br->b s n r', db_base,  phi)                # [B,S,Nx,T]
            dG_dK_t = torch.einsum('bsl,br->b s l r', dK_lt,    phi)                # [B,S,Lt,T]

            # reshape into OSTP: (B,1, Pseg, S) then flatten S*Pseg
            dA_blk = dG_da_t.permute(0, 2, 1).unsqueeze(1)                          # [B,1,T,S]
            dB_blk = dG_db_t.permute(0, 2, 3, 1).contiguous().view(B, 1, Nx*T, S)   # [B,1,Nx*T,S]
            dK_blk = dG_dK_t.permute(0, 2, 3, 1).contiguous().view(B, 1, Lt*T, S)   # [B,1,Lt*T,S]

            dG_block = torch.cat([dA_blk, dB_blk, dK_blk], dim=2)                   # [B,1,Pseg,S]
            J = dG_block.permute(0, 1, 3, 2).contiguous().view(B, self.Nout_size, S*T*(1+Nx+Lt))
            return J

    # Param-Jacobian J_{f,θ} from cache (f‑semantics), packed OSTP  [B,O,P] or [B,P]
    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian in **OSTP** column order for the time‑conditioned model.

        Packing per segment (Pseg = T*(1 + Nx + Lt)):
            [ a(T) , b(Nx*T) , K_lower(Lt*T) ]
        """
        # ---------- unpack ----------
        Nx   = cache['Nx']
        S    = cache['S']
        Lt   = cache['Lt']
        T    = cache['T']
        tri  = cache['tri']

        alpha = cache['alpha']          # (B,S)
        G     = cache['G']              # (B,S)
        f     = cache['f']              # (B,1)
        xb    = cache['xb']             # (B,S,Nx)
        Sxb   = cache['Sxb']            # (B,S,Nx)
        A     = cache['A']              # (B,S,Nx,Nx)
        A_invT= cache['A_inv_T']        # (B,S,Nx,Nx)
        phi   = cache['phi']            # (B,T)
        dA_dK_lt = cache['dA_dK_lt']    # (B,S,Lt)  Softplus chain on diag, 1 elsewhere

        B = G.size(0)
        O = 1
        Pseg = T * (1 + Nx + Lt)
        Ptot = S * Pseg

        # ---------- partials w.r.t. time-basis parameters ----------
        # a(T):  ∂f/∂a_{s,r} = φ_r · α_s · (G_s - f)
        delta  = (G - f)                                    # (B,S)
        dG_da_t = (alpha * delta).unsqueeze(2) * phi.unsqueeze(1)    # (B,S,T)
        dG_da   = dG_da_t.permute(0, 2, 1).unsqueeze(1)              # (B,1,T,S)

        # b(Nx*T):  ∂f/∂b_{s,n,r} = φ_r · α_s G_s · Sxb_{s,n}
        factor = (alpha * G)                                          # (B,S)
        base_b = factor.unsqueeze(-1) * Sxb                           # (B,S,Nx)
        dG_db_t= base_b.unsqueeze(-1) * phi.unsqueeze(1).unsqueeze(1) # (B,S,Nx,T)
        dG_db  = dG_db_t.permute(0, 2, 3, 1).contiguous().view(B, 1, Nx*T, S)  # (B,1,NxT,S)

        # K_lower(Lt*T):  ∂f/∂K_{s,ℓ,r} = φ_r · α_s G_s · T_eff_{s,ℓ}
        # where T_eff = [A^{-T} - (x-b)(x-b)^T A]_lower * dA/dK (Softplus chain on diag)
        outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)                  # (B,S,Nx,Nx)
        Tmat   = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)   # (B,S,Nx,Nx)
        T_lt   = Tmat[:, :, tri[0], tri[1]]                           # (B,S,Lt)
        T_eff  = T_lt * dA_dK_lt                                      # (B,S,Lt)
        dG_dK_t= torch.einsum('bs, bsl, bt -> bslt', factor, T_eff, phi)         # (B,S,Lt,T)
        dG_dK  = dG_dK_t.permute(0, 2, 3, 1).contiguous().view(B, 1, Lt*T, S)    # (B,1,LtT,S)

        # ---------- pack OSTP: (B,1,Pseg,S) -> (B,1,S,Pseg) -> (B,1,P) ----------
        dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)             # (B,1,Pseg,S)
        dG_block = dG_block.permute(0, 1, 3, 2).contiguous()           # (B,1,S,Pseg)
        J_full   = dG_block.view(B, O, Ptot)                           # (B,1,P)

        if out_dim is not None:
            return J_full[:, 0]                                        # (B,P)
        return J_full                                                  # (B,1,P)

    # ∂/∂x of param-Jacobian: J_{∂f/∂x,θ} for chosen segments  [B,O,Nx,S*Pseg]
    def grad_analytic_jacobian(self, x, t, segments):
        """
        Time-conditioned analogue of P_Model.grad_analytic_jacobian.
        Output: [B, 1, Nx, S*Pseg] with Pseg = T*(1+Nx+Lt).
        Packing per segment: [ a(T) | b(Nx*T) | K_lower(Lt*T) ].
        """
        with torch.no_grad():
            device, dtype = x.device, x.dtype
            B, Nx = x.shape
            seg_t = self._require_full_mixture_segments(segments, device=device)
            S     = seg_t.numel()
            Lt    = (Nx * (Nx + 1)) // 2
            tri   = torch.tril_indices(Nx, Nx, 0, device=device)
            T     = int(getattr(self, "T", 1))
            Pseg  = T * (1 + Nx + Lt)

            # time features
            phi = self._phi(t).to(device=device, dtype=dtype)                       # [B,T]

            # parameters (global softmax over all segments)
            a_list, b_list, c_list, K_list = self.get_parameters()

            a_coef_all = torch.stack([ap.view(T)      for ap in a_list], dim=0)     # [S_tot,T]
            b_coef_all = torch.stack([bp.view(Nx, T)  for bp in b_list], dim=0)     # [S_tot,Nx,T]
            k_coef_all = torch.stack([kp.view(Lt, T)  for kp in K_list], dim=0)     # [S_tot,Lt,T]

            logits_all = torch.einsum('bt,st->bs', phi, a_coef_all)                 # [B,S_tot]
            alpha_all  = torch.softmax(logits_all, dim=1)                           # [B,S_tot]
            alpha      = alpha_all.index_select(1, seg_t)                           # [B,S]

            b_coef = b_coef_all.index_select(0, seg_t)                              # [S,Nx,T]
            k_coef = k_coef_all.index_select(0, seg_t)                              # [S,Lt,T]

            # evaluate at time t
            b_t = torch.einsum('bt,snt->bsn', phi, b_coef)                          # [B,S,Nx]
            K_t = torch.einsum('bt,slt->bsl', phi, k_coef)                          # [B,S,Lt]

            # A with Softplus diag
            A_raw = torch.zeros(B, S, Nx, Nx, dtype=dtype, device=device)
            A_raw[:, :, tri[0], tri[1]] = K_t
            idx = torch.arange(Nx, device=device)
            Adiag_raw = A_raw[:, :, idx, idx]                                       # [B,S,Nx]
            Adiag     = torch.nn.functional.softplus(Adiag_raw) + self.eps_diag
            A = A_raw.clone(); A[:, :, idx, idx] = Adiag

            # forward pieces
            Omega  = torch.einsum('bsik,bsjk->bsij', A, A)                          # [B,S,Nx,Nx]
            xb     = x[:, None, :] - b_t                                            # [B,S,Nx]
            Sxb    = torch.einsum('bsij,bsj->bsi', Omega, xb)                       # [B,S,Nx]
            normal = (self.invsqrt2pi ** Nx) * Adiag.prod(dim=-1)                   # [B,S]
            quad   = (xb * Sxb).sum(dim=-1)                                         # [B,S]
            G      = normal * torch.exp(-0.5 * quad)                                # [B,S]
            factor = alpha * G                                                      # [B,S]
            g      = -torch.einsum('bs,bsn->bn', factor, Sxb)                       # [B,Nx]

            # --------------------------- a-block over time ---------------------------
            # base: ∂g/∂a_k = -α_k ( G_k v_k + g )
            term1_a   = factor.unsqueeze(-1) * Sxb                                  # [B,S,Nx]
            term2_a   = alpha.unsqueeze(-1) * g.unsqueeze(1)                         # [B,S,Nx]
            dGrad_a_0 = -(term1_a + term2_a)                                        # [B,S,Nx]
            dGrad_a_t = torch.einsum('bsn,br->bsnr', dGrad_a_0, phi)                # [B,S,Nx,T]
            dGrad_da  = dGrad_a_t.permute(0, 2, 3, 1).contiguous().unsqueeze(1)     # [B,1,Nx,T,S]

            # --------------------------- b-block over time ---------------------------
            # base: ∂g/∂b_k = -α_k G_k [ v vᵀ - Ω ]
            rank1     = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)                     # [B,S,Nx,Nx]
            diff      = rank1 - Omega                                               # [B,S,Nx,Nx]
            dGrad_b_0 = -factor.view(B, S, 1, 1) * diff                             # [B,S,Nx,Nx]
            dGrad_b_t = torch.einsum('bsij,br->bsijr', dGrad_b_0, phi)              # [B,S,Nx,Nx,T]
            dGrad_db  = dGrad_b_t.permute(0, 2, 3, 4, 1).contiguous()               # [B,Nx,Nx,T,S]
            dGrad_db  = dGrad_db.view(B, 1, Nx, Nx*T, S)                             # [B,1,Nx,Nx*T,S]

            # --------------------------- K/A-block over time -------------------------
            # A^{-T}, T, y, plus Softplus chain on diag(K)
            I      = torch.eye(Nx, dtype=dtype, device=device).expand(B, S, Nx, Nx)
            A_inv  = torch.linalg.solve_triangular(A, I, upper=False)               # [B,S,Nx,Nx]
            A_invT = A_inv.transpose(-1, -2).contiguous()

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                             # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)              # [B,S,Nx,Nx]
            AT    = A.transpose(-1, -2)
            y     = torch.einsum('bsij,bsj->bsi', AT, xb)                           # [B,S,Nx]

            term1_K = Tmat.unsqueeze(2) * Sxb.unsqueeze(-1).unsqueeze(-1)           # [B,S,Nx_m,Nx_i,Nx_l]
            eyeMI   = torch.eye(Nx, dtype=dtype, device=device).view(1,1,Nx,Nx,1)
            term2_K = eyeMI * y.unsqueeze(2).unsqueeze(3)                           # [B,S,Nx_m,Nx_i,Nx_l]
            term3_K = torch.einsum('bsml,bsi->bsmil', A, xb)                        # [B,S,Nx_m,Nx_i,Nx_l]

            dGrad_K_6D = -factor.view(B, S, 1, 1, 1) * (term1_K + term2_K + term3_K) # [B,S,Nx,Nx,Nx]
            dGrad_K    = dGrad_K_6D[:, :, :, tri[0], tri[1]]                        # [B,S,Nx,Lt]

            # chain for diag(K)->diag(A)=softplus(..)
            sig_diag = torch.sigmoid(Adiag_raw)                                     # [B,S,Nx]
            lt_mask  = (tri[0] == tri[1])                                           # [Lt]
            dA_dK_lt = torch.ones(B, S, Lt, dtype=dtype, device=device)
            if lt_mask.any():
                lt_diag_idx = torch.nonzero(lt_mask, as_tuple=False).squeeze(-1)    # [Nd]
                diag_i      = tri[0][lt_diag_idx]
                dA_dK_lt[:, :, lt_diag_idx] = sig_diag[:, :, diag_i]
            dGrad_K = dGrad_K * dA_dK_lt.unsqueeze(2)                                # [B,S,Nx,Lt]

            # time expansion
            dGrad_K_t = torch.einsum('bsnl,br->bsnlr', dGrad_K, phi)                 # [B,S,Nx,Lt,T]
            dGrad_dK  = dGrad_K_t.permute(0, 2, 3, 4, 1).contiguous()                # [B,Nx,Lt,T,S]
            dGrad_dK  = dGrad_dK.view(B, 1, Nx, Lt*T, S)                              # [B,1,Nx,Lt*T,S]

            # ----- concatenate per segment and flatten to [B,1,Nx,S*Pseg] -----
            dGrad_block = torch.cat([dGrad_da, dGrad_db, dGrad_dK], dim=3)           # [B,1,Nx,Pseg,S]
            dGrad_block = dGrad_block.permute(0, 1, 2, 4, 3).contiguous()            # [B,1,Nx,S,Pseg]
            return dGrad_block.view(B, 1, Nx, S*Pseg)

    # ------------------------------------------------------------------
    # First‑order JVP/VJP in parameter space (f‑semantics):
    # ------------------------------------------------------------------

    # Param JVP: (J_{f,θ} · v)  [B,O] or [B]
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product  J · v  for the time-conditioned PDF.

        Packing per (active) segment uses time-expanded blocks:
            [ a(T) | b(Nx*T) | K_lower(Lt*T) ]  → Pseg = T*(1+Nx+Lt).

        Returns
        -------
        (B,1) tensor (single output).
        """
        # Unpack
        Nx, S, Lt, T = cache["Nx"], cache["S"], cache["Lt"], cache["T"]
        tri         = cache["tri"]
        phi         = cache["phi"]              # [B,T]
        alpha       = cache["alpha"]            # [B,S]
        G           = cache["G"]                # [B,S]
        f           = cache["f"]                # [B,1]
        xb          = cache["xb"]               # [B,S,Nx]
        Sxb         = cache["Sxb"]              # [B,S,Nx]
        A           = cache["A"]                # [B,S,Nx,Nx]
        A_invT      = cache["A_inv_T"]          # [B,S,Nx,Nx]
        dA_dK_lt    = cache["dA_dK_lt"]         # [B,S,Lt]

        G.size(0)

        # Parse v into time-expanded blocks: [a(T) | b(Nx*T) | K(Lt*T)]
        v_flat = v.to(G).reshape(-1)                            # (S*Pseg,)
        Pseg   = T * (1 + Nx + Lt)
        assert v_flat.numel() == S * Pseg, "incompatible v length for (S,T,Nx,Lt)"
        v_seg  = v_flat.view(S, Pseg)

        off0 = 0
        v_a = v_seg[:, off0 : off0 + T].contiguous()            # [S,T]
        off0 += T
        v_b = v_seg[:, off0 : off0 + Nx*T].contiguous().view(S, Nx, T)   # [S,Nx,T]
        off0 += Nx*T
        v_K = v_seg[:, off0 : off0 + Lt*T].contiguous().view(S, Lt, T)   # [S,Lt,T]

        # Common factors
        delta  = (G - f)                                        # [B,S]
        factor = (alpha * G)                                    # [B,S]

        # a-block: ∑_{s,r} v_a[s,r] · φ_b[r] · α_bs (G_bs - f_b)
        term_a = torch.einsum('bs,br,sr->b', alpha*delta, phi, v_a)      # [B]

        # b-block: ∑_{s,n,r} v_b[s,n,r] · φ_b[r] · (αG)_{bs} · Sxb_{bsn}
        term_b = torch.einsum('bs,bsn,br,snr->b', factor, Sxb, phi, v_b) # [B]

        # K/A-block (lower-tri) with Softplus(diag) chain and time basis
        outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)                      # [B,S,Nx,Nx]
        Tmat   = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)       # [B,S,Nx,Nx]
        T_lt   = Tmat[:, :, tri[0], tri[1]]                               # [B,S,Lt]
        T_eff  = T_lt * dA_dK_lt                                          # [B,S,Lt]

        # ∑_{s,l,r} v_K[s,l,r] · φ_b[r] · (αG)_{bs} · T_eff_{bsl}
        term_K = torch.einsum('bs,bsl,br,slr->b', factor, T_eff, phi, v_K)# [B]

        jvp = term_a + term_b + term_K
        return jvp.unsqueeze(1)                                           # [B,1]

    # Param VJP: (J_{f,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        alpha, G, f, xb, Sxb = cache["alpha"], cache["G"], cache["f"], cache["xb"], cache["Sxb"]
        A, A_inv_T, tri, S = cache["A"], cache["A_inv_T"], cache["tri"], cache["S"]
        phi, dA_dK_lt = cache["phi"], cache["dA_dK_lt"]
        B = G.size(0)
        v = v.reshape(B).to(G)
        da = alpha*(G - f)
        factor = alpha*G
        db = factor.unsqueeze(-1)*Sxb
        outer = xb.unsqueeze(-1)*xb.unsqueeze(-2)
        Tmat = A_inv_T - torch.einsum('bsij,bsjk->bsik', outer, A)
        T_lt = Tmat[:, :, tri[0], tri[1]]
        dK = factor.unsqueeze(-1)*(T_lt*dA_dK_lt)
        v_da_phi = torch.einsum('b,bs,br->sr', v, da, phi)
        v_db_phi = torch.einsum('b,bsn,br->snr', v, db, phi)
        v_dK_phi = torch.einsum('b,bsl,br->slr', v, dK, phi)
        parts = []
        for s in range(S):
            parts.append(torch.cat([v_da_phi[s].reshape(-1), v_db_phi[s].reshape(-1), v_dK_phi[s].reshape(-1)]))
        return torch.cat(parts).unsqueeze(0).to(G.dtype)

    # ------------------------------------------------------------------
    # Gauss-Newton/LM in parameter space for f:
    # ------------------------------------------------------------------

    # Gauss–Newton/LM Hessian in θ for f: J_{f,θ}ᵀ J_{f,θ}  [O,P,P] or [1,P,P]
    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Gauss–Newton / exact J^T J over the scalar output f(x|t):
            H = sum_b g_b g_b^T,  g_b = ∂f_b / ∂θ,
        with time-expanded packing per segment:
            [a(T) | b(Nx*T) | K_lower(Lt*T)]  →  Pseg = T*(1+Nx+Lt).
        """
        import torch
        with torch.no_grad():
            # ---------- unpack ----------
            Nx, S, Lt, T = cache["Nx"], cache["S"], cache["Lt"], cache["T"]
            tri          = cache["tri"]
            phi          = cache["phi"]              # [B,T]
            alpha        = cache["alpha"]            # [B,S]
            G            = cache["G"]                # [B,S]
            f            = cache["f"]                # [B,1]
            xb           = cache["xb"]               # [B,S,Nx]
            Sxb          = cache["Sxb"]              # [B,S,Nx]
            A            = cache["A"]                # [B,S,Nx,Nx]
            A_invT       = cache["A_inv_T"]          # [B,S,Nx,Nx]
            dA_dK_lt     = cache["dA_dK_lt"]         # [B,S,Lt]
            B = G.size(0)

            # ---------- first-order blocks g_b ----------
            delta  = G - f                           # [B,S]
            # a(T): ∂f/∂a_{s,r} = φ_r · α_s · (G_s - f)
            g_a = (alpha * delta).unsqueeze(-1) * phi[:, None, :]                   # [B,S,T]

            # b(Nx*T): ∂f/∂b_{s,n,r} = φ_r · α_s G_s · Sxb_{s,n}
            factor = (alpha * G)                                                       # [B,S]
            g_b = factor.unsqueeze(-1).unsqueeze(-1) * Sxb.unsqueeze(-1) * phi[:, None, None, :]  # [B,S,Nx,T]

            # K_lt(Lt*T): ∂f/∂K_{s,ℓ,r} = φ_r · α_s G_s · (T_lt ⊙ dA_dK_lt)_ℓ
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                              # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)              # [B,S,Nx,Nx]
            T_lt  = Tmat[:, :, tri[0], tri[1]]                                      # [B,S,Lt]
            T_eff = T_lt * dA_dK_lt                                                 # [B,S,Lt]
            g_K   = factor.unsqueeze(-1).unsqueeze(-1) * T_eff.unsqueeze(-1) * phi[:, None, None, :]  # [B,S,Lt,T]

            # ---------- flatten per segment ----------
            Pseg = T * (1 + Nx + Lt)
            g_a_f = g_a                                  # [B,S,T]
            g_b_f = g_b.reshape(B, S, Nx*T)              # [B,S,Nx*T]
            g_K_f = g_K.reshape(B, S, Lt*T)              # [B,S,Lt*T]
            Gmat  = torch.cat([g_a_f, g_b_f, g_K_f], dim=2).reshape(B, S * Pseg)  # [B, P]

            # ---------- accumulate H = Σ_b w_b G_b^T G_b ----------
            sw = cache.get('sample_weights')
            if sw is None:
                H = torch.einsum('bi,bj->ij', Gmat, Gmat)                          # [P,P]
            else:
                w = torch.as_tensor(sw, device=Gmat.device, dtype=Gmat.dtype).flatten()
                H = torch.einsum('b,bi,bj->ij', w, Gmat, Gmat)

            return H.unsqueeze(0).to(self.dtype).contiguous()                       # (1,P,P)

    # Exact diagonal of Gauss–Newton/LM Hessian in θ for f  [O,P] or [1,P]
    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Diagonal of J^T J for the scalar f(x|t), using cached tensors.
        Packing per segment: [a(T) | b(Nx*T) | K_lower(Lt*T)].
        """
        import torch
        with torch.no_grad():
            # ---------- unpack ----------
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri          = cache['tri']
            phi          = cache['phi']                # [B,T]

            alpha = cache['alpha']                     # [B,S]
            G     = cache['G']                         # [B,S]
            f     = cache['f']                         # [B,1]
            xb    = cache['xb']                        # [B,S,Nx]
            Sxb   = cache['Sxb']                       # [B,S,Nx]
            A     = cache['A']                         # [B,S,Nx,Nx]
            A_invT= cache['A_inv_T']                   # [B,S,Nx,Nx]
            dA_dK_lt = cache['dA_dK_lt']               # [B,S,Lt]

            B = G.size(0)
            Pseg = T * (1 + Nx + Lt)

            # ---------- map sample weights to [B] and [B,Nx] ----------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_b  = G.new_ones(B)                   # [B]
                w_bN = G.new_ones(B, Nx)               # [B,Nx]
            else:
                w_raw = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if   w_raw.ndim == 1:                  # [B]
                    w_b  = w_raw
                    w_bN = w_raw[:, None].expand(B, Nx)
                elif w_raw.ndim == 2:
                    if   w_raw.size(1) == 1:           # [B,1]
                        w_b  = w_raw[:, 0]
                        w_bN = w_b[:, None].expand(B, Nx)
                    elif w_raw.size(1) == Nx:          # [B,Nx]
                        w_bN = w_raw
                        w_b  = w_raw.mean(dim=1)
                    else:                               # treat like [B,O] with O=1
                        w_b  = w_raw.squeeze(-1)
                        w_bN = w_b[:, None].expand(B, Nx)
                elif w_raw.ndim == 3:
                    if w_raw.size(1) == 1 and w_raw.size(2) == Nx:   # [B,1,Nx]
                        w_bN = w_raw[:, 0, :]
                    elif w_raw.size(1) == Nx and w_raw.size(2) == 1: # [B,Nx,1]
                        w_bN = w_raw[:, :, 0]
                    else:
                        w_bN = w_raw.reshape(B, -1).mean(dim=1, keepdim=True).expand(B, Nx)
                    w_b = w_bN.mean(dim=1)
                else:
                    w_b  = G.new_ones(B)
                    w_bN = G.new_ones(B, Nx)

            # ---------- Jacobian squares (block-wise) ----------
            delta = G - f                                              # [B,S]
            # a(T): (φ · α · (G-f))^2
            g_a_sq = ((alpha * delta).unsqueeze(-1) * phi[:, None, :]).pow(2)           # [B,S,T]

            # b(Nx*T): (φ · αG · Sxb)^2
            factor = (alpha * G)                                       # [B,S]
            g_b_sq = (factor.unsqueeze(-1).unsqueeze(-1) * Sxb.unsqueeze(-1) *
                    phi[:, None, None, :]).pow(2)                                   # [B,S,Nx,T]

            # K_lt(Lt*T): (φ · αG · (T_lt ⊙ dA_dK_lt))^2
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                               # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)               # [B,S,Nx,Nx]
            T_lt  = Tmat[:, :, tri[0], tri[1]]                                       # [B,S,Lt]
            T_eff = T_lt * dA_dK_lt                                                  # [B,S,Lt]
            g_K_sq = (factor.unsqueeze(-1).unsqueeze(-1) * T_eff.unsqueeze(-1) *
                    phi[:, None, None, :]).pow(2)                                   # [B,S,Lt,T]

            # ---------- weighted sums over the batch ----------
            # a(T) uses w_b over B
            diag_a = torch.einsum('b,bst->st', w_b,  g_a_sq)                          # [S,T]
            # b(Nx*T) uses w_bN over (B,Nx)
            diag_b = torch.einsum('bn,bsnt->snt', w_bN, g_b_sq)                       # [S,Nx,T]
            # K(Lt*T) uses w_b over B
            diag_K = torch.einsum('b,bslt->slt', w_b,  g_K_sq)                         # [S,Lt,T]

            # ---------- pack per segment ----------
            diag = torch.cat([
                diag_a,                                        # [S, T]
                diag_b.reshape(S, Nx*T),                       # [S, Nx*T]
                diag_K.reshape(S, Lt*T)                        # [S, Lt*T]
            ], dim=1)                                          # [S, Pseg]

            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Gradient model (∂f/∂x) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for gradient model: (J_{∂f/∂x,θ} · v)  [B,O,Nx] or [B,Nx]
    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        J_grad @ v for the time‑conditioned model.
        Packing per segment: [a(T) | b(Nx*T) | K_lower(Lt*T)].
        Returns [B,Nx] if out_dim is int, else [B,1,Nx].
        """
        with torch.no_grad():
            Nx, S, Lt, T = cache["Nx"], cache["S"], cache["Lt"], cache["T"]
            tri = cache["tri"]
            phi = cache["phi"]                  # [B,T]
            alpha, G, _f = cache["alpha"], cache["G"], cache["f"]   # [B,S], [B,S], [B,1]
            xb, Sxb = cache["xb"], cache["Sxb"]                    # [B,S,Nx]
            A, A_invT = cache["A"], cache["A_inv_T"]               # [B,S,Nx,Nx]
            Omega = cache["Omega"]                                  # [B,S,Nx,Nx]
            dA_dK_lt = cache["dA_dK_lt"]                           # [B,S,Lt]
            Bsz = G.size(0)

            # Parse v -> δa(T), δb(Nx,T), δK(Lt,T)
            v_flat = v.reshape(-1).to(G)
            Pseg = T * (1 + Nx + Lt)
            assert v_flat.numel() == S * Pseg, "incompatible v length for (S,T,Nx,Lt)"
            v_seg = v_flat.view(S, Pseg)
            da_coef = v_seg[:, 0:T]                                 # [S,T]
            db_coef = v_seg[:, T:T+Nx*T].view(S, Nx, T)             # [S,Nx,T]
            dK_coef = v_seg[:, T+Nx*T:].view(S, Lt, T)              # [S,Lt,T]

            # Time mixing to per-(B,S,*) tangents
            s_a = alpha * torch.einsum('br,sr->bs', phi, da_coef)   # [B,S]  (α · δlogits)
            db  = torch.einsum('br,snr->bsn', phi, db_coef)         # [B,S,Nx]
            dK  = torch.einsum('br,slr->bsl', phi, dK_coef)         # [B,S,Lt]
            dK  = dK * dA_dK_lt                                     # chain for diag(K)->A

            # δA from dK (lower-tri)
            dA = torch.zeros(Bsz, S, Nx, Nx, dtype=G.dtype, device=G.device)
            dA[:, :, tri[0], tri[1]] = dK

            factor = alpha * G                                      # [B,S]
            g = -torch.einsum('bs,bsn->bn', factor, Sxb)            # ∇_x f  [B,Nx]

            # -- a-block ---------------------------------------------------------
            # Jv_a = -∑_s (s_a·G) Sxb  - (∑_s s_a) g
            term_a1 = -torch.einsum('bs,bsn->bn', G * s_a, Sxb)
            term_a2 = -g * s_a.sum(dim=1, keepdim=True)
            Jv_a = term_a1 + term_a2

            # -- b-block ---------------------------------------------------------
            # proj = <Sxb, db>,  Ω db uses batch Ω
            proj  = (Sxb * db).sum(dim=-1)                           # [B,S]
            Jv_b1 = -torch.einsum('bs,bsn->bn', factor * proj, Sxb)
            Om_db = torch.einsum('bsnj,bsj->bsn', Omega, db)         # [B,S,Nx]
            Jv_b2 =  torch.einsum('bs,bsn->bn', factor, Om_db)
            Jv_b  = Jv_b1 + Jv_b2

            # -- K/A-block -------------------------------------------------------
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)              # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)
            inner = torch.einsum('bsij,bsij->bs', Tmat, dA)          # [B,S]
            Jv_k1 = -torch.einsum('bs,bsn->bn', factor * inner, Sxb)

            AT    = A.transpose(-1, -2)
            y     = torch.einsum('bsij,bsj->bsi', AT, xb)            # Aᵀ xb
            dA_y  = torch.einsum('bsij,bsj->bsi', dA,  y)
            Jv_k2a = -torch.einsum('bs,bsn->bn', factor, dA_y)

            dAT_xb    = torch.einsum('bsji,bsj->bsi', dA, xb)        # δAᵀ xb
            A_dAT_xb  = torch.einsum('bsij,bsj->bsi', A, dAT_xb)
            Jv_k2b = -torch.einsum('bs,bsn->bn', factor, A_dAT_xb)

            Jv = (Jv_a + Jv_b + Jv_k2a + Jv_k2b + Jv_k1).to(self.dtype)
            return Jv if out_dim is not None else Jv.unsqueeze(1)

    # Param VJP for gradient model: (J_{∂f/∂x,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def grad_analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        (J_{∂f/∂x})^T @ v for the time‑conditioned model.
        Output packed per segment as [a(T) | b(Nx*T) | K_lower(Lt*T)] → (1, S*Pseg).
        """
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']
            phi = cache['phi']                        # [B,T]

            alpha = cache['alpha']                    # [B,S]
            G     = cache['G']                        # [B,S]
            xb    = cache['xb']                       # [B,S,Nx]
            Sxb   = cache['Sxb']                      # [B,S,Nx]
            A     = cache['A']                        # [B,S,Nx,Nx]
            A_invT= cache['A_inv_T']                  # [B,S,Nx,Nx]
            Omega = cache['Omega']                    # [B,S,Nx,Nx]
            dA_dK_lt = cache['dA_dK_lt']              # [B,S,Lt]

            B = G.size(0)
            Pseg = T * (1 + Nx + Lt)

            # Normalize v to [B,Nx]
            v_flat = v.reshape(B, -1)
            if v_flat.size(1) != Nx:
                v_flat = v_flat.view(B, -1)[:, :Nx].contiguous()

            # Common contractions
            c = torch.einsum('bm,bsm->bs', v_flat, Sxb)        # [B,S]
            factor = alpha * G                                 # [B,S]

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)        # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)  # [B,S,Nx,Nx]

            AT      = A.transpose(-1, -2)
            AT_xb   = torch.einsum('bsij,bsj->bsi', AT, xb)    # [B,S,Nx]
            AT_v    = torch.einsum('bsij,bj->bsi',  AT, v_flat)# [B,S,Nx]
            Sv      = torch.einsum('bsij,bj->bsi',  Omega, v_flat)      # [B,S,Nx]

            # ---------- a-block over time basis ----------
            # g_a[s,r] = -Σ_b φ[b,r] α[b,s] [ G[b,s] c[b,s] - Σ_{s'} α[b,s']G[b,s']c[b,s'] ]
            Gc = G * c                                           # [B,S]
            total_b = (factor * c).sum(dim=1, keepdim=True)      # [B,1]
            bracket = Gc - total_b                               # [B,S]
            g_a = -torch.einsum('bs,bs,br->sr', alpha, bracket, phi)  # [S,T]

            # ---------- b-block over time basis ----------
            # g_b[s,n,r] = -Σ_b φ[b,r] αG c Sxb + Σ_b φ[b,r] αG Sv
            termA = torch.einsum('bs,bsn,br->snr', (factor * c), Sxb, phi)  # [S,Nx,T]
            termB = torch.einsum('bs,bsi,br->sir', factor, Sv,    phi)      # [S,Nx,T]
            g_b = -termA + termB                                            # [S,Nx,T]

            # ---------- K/A-block with Softplus chain ----------
            vwT   = torch.einsum('bi,bsj->bsij', v_flat, AT_xb)             # [B,S,Nx,Nx]
            xb_u  = torch.einsum('bsi,bsj->bsij', xb, AT_v)                 # [B,S,Nx,Nx]
            gK_b  = -( factor.unsqueeze(-1).unsqueeze(-1) *
                    ( (c.unsqueeze(-1).unsqueeze(-1) * Tmat) + (vwT + xb_u) ) )      # [B,S,Nx,Nx]
            gK_lt_b = gK_b[:, :, tri[0], tri[1]] * dA_dK_lt                              # [B,S,Lt]
            g_K = torch.einsum('bsl,br->slr', gK_lt_b, phi)                              # [S,Lt,T]

            # Pack [a(T) | b(Nx*T) | K(Lt*T)] per segment
            parts = []
            for s in range(S):
                parts.append(torch.cat([g_a[s], g_b[s].reshape(-1), g_K[s].reshape(-1)]))
            return torch.cat(parts).reshape(1, S*Pseg).to(G.dtype).contiguous()

    # Gauss–Newton/LM Hessian in θ for gradient model: J_{∂f/∂x,θ}ᵀ J_{∂f/∂x,θ}  [O,P,P]/[1,P,P]
    def grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        GN/LM Hessian for the gradient model of the time‑conditioned PDF:
            H = J_grad^T J_grad,   J_grad = ∂(∇_x f) / ∂θ_time
        Packing per segment: [a(T), b(Nx*T), K_lower(Lt*T)] with Lt = Nx(Nx+1)/2.
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri          = cache['tri']

            # cached pieces (all batched in B and S)
            alpha  = cache['alpha']      # [B,S]
            G      = cache['G']          # [B,S]
            xb     = cache['xb']         # [B,S,Nx]
            Sxb    = cache['Sxb']        # [B,S,Nx]
            A      = cache['A']          # [B,S,Nx,Nx]
            AinvT  = cache['A_inv_T']    # [B,S,Nx,Nx]
            Omega  = cache['Omega']      # [B,S,Nx,Nx]
            phi    = cache['phi']        # [B,T]
            dA_dK  = cache['dA_dK_lt']   # [B,S,Lt]  (Softplus chain on diag entries)

            B = G.size(0)
            Pseg = T*(1 + Nx + Lt)

            # common factors
            factor  = alpha * G                                  # [B,S]
            grad_f  = -torch.einsum('bs,bsn->bn', factor, Sxb)   # [B,Nx]

            # Two phi expansions:
            phi_bst4 = phi[:, None, None, :]            # [B, 1, 1, T]    -> for J_a
            phi_bst5 = phi[:, None, None, None, :]      # [B, 1, 1, 1, T] -> for J_b, J_K

            # ---------- a-block (T coefficients per segment) ----------
            v_j   = -G.unsqueeze(-1) * Sxb                                    # [B,S,Nx]
            J_a0  = alpha.unsqueeze(-1) * (v_j - grad_f[:, None, :])          # [B,S,Nx]
            J_a   = (J_a0.unsqueeze(-1) * phi_bst4).permute(0, 2, 1, 3)       # [B,Nx,S,T]

            # ---------- b-block (Nx*T per segment) ----------
            Sxb_outer = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)               # [B,S,Nx,Nx]
            J_b0 = factor.view(B, S, 1, 1) * (Omega - Sxb_outer)              # [B,S,Nx,Nx]
            J_b  = (J_b0.unsqueeze(-1) * phi_bst5).permute(0, 2, 1, 3, 4)     # [B,Nx,S,Nx,T]

            # ---------- K-block (Lt*T per segment) w/ Softplus(diag) chain ----------
            AT   = A.transpose(-1, -2)
            u    = torch.einsum('bsij,bsj->bsi', AT, xb)         # [B,S,Nx] = A^T (x-b)
            SxbE = Sxb.unsqueeze(3).unsqueeze(4)                 # [B,S,Nx,1,1]
            AinvE= AinvT.unsqueeze(2)                            # [B,S,1,Nx,Nx]
            termA= SxbE * AinvE                                  # [B,S,Nx,I,J]
            YI   = xb.unsqueeze(2).unsqueeze(4)                  # [B,S,1,I,1]
            UJ   = u.unsqueeze(2).unsqueeze(3)                   # [B,S,1,1,J]
            termB= YI * UJ * SxbE                                # [B,S,Nx,I,J]
            Amj  = A.unsqueeze(3)                                # [B,S,Nx,1,J]
            termC= YI * Amj                                      # [B,S,Nx,I,J]
            eyeMI= torch.eye(Nx, dtype=A.dtype, device=A.device).view(1,1,Nx,Nx,1)
            termD= eyeMI * UJ                                    # [B,S,Nx,I,J]

            J_A_5d = -factor.view(B,S,1,1,1) * (termA - termB + termC + termD)     # [B,S,Nx,I,J]
            J_A_lt = J_A_5d[:, :, :, tri[0], tri[1]]                               # [B,S,Nx,Lt]
            J_K0   = J_A_lt * dA_dK.unsqueeze(2)                                   # [B,S,Nx,Lt]
            J_K  = (J_K0.unsqueeze(-1) * phi_bst5).permute(0, 2, 1, 3, 4)     # [B,Nx,S,Lt,T]

            # ---------- pack [a(T) | b(Nx*T) | K(Lt*T)] ----------
            J_b_flat = J_b.view(B, Nx, S, Nx*T)
            J_k_flat = J_K.view(B, Nx, S, Lt*T)
            J_seg    = torch.cat([J_a, J_b_flat, J_k_flat], dim=-1)           # [B,Nx,S,Pseg]
            J_flat   = J_seg.view(B, Nx, S * Pseg)                            # [B,Nx,P]

            # ---------- accumulate H = Σ_{b,n} w_{b,n} · JᵀJ ----------
            sw = cache.get('sample_weights', None)
            if sw is None:
                H = torch.einsum('bni,bnj->ij', J_flat, J_flat)      # [P,P]
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                 w_eff = w[:, None].expand(B, Nx)
                elif w.ndim == 2:
                    if   w.size(1) == 1:          w_eff = w[:, :1].expand(B, Nx)
                    elif w.size(1) == Nx:         w_eff = w
                    else:                          w_eff = w.squeeze(-1)[:, None].expand(B, Nx)
                elif w.ndim == 3:
                    if   w.size(2) == 1:          w_eff = w.squeeze(-1)
                    elif w.size(1) == 1:          w_eff = w[:, 0, :]
                    else:                          w_eff = w.reshape(B, -1).mean(-1, keepdim=True).expand(B, Nx)
                else:
                    w_eff = torch.ones(B, Nx, device=J_flat.device, dtype=J_flat.dtype)
                H = torch.einsum('bn,bni,bnj->ij', w_eff, J_flat, J_flat)  # [P,P]

            return H.unsqueeze(0).to(self.dtype).contiguous()  # (1, P, P)

    # Diagonal of Gauss–Newton/LM Hessian in θ for gradient model  [O,P]/[1,P]
    def grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the GN/LM Hessian for the gradient model of P_Cond_Model.
        Packing per segment: [a(T), b(Nx*T), K_lower(Lt*T)] with Lt = Nx(Nx+1)/2.
        """
        import torch
        with torch.no_grad():
            x    = cache['x']                  # [B,Nx]
            Nx   = cache['Nx']
            S    = cache['S']
            Lt   = cache['Lt']
            T    = cache['T']
            tri  = cache['tri']

            alpha = cache['alpha']             # [B,S]
            G     = cache['G']                 # [B,S]
            v     = cache['Sxb']               # [B,S,Nx]   (Ω (x-b))
            xb    = cache['xb']                # [B,S,Nx]
            A     = cache['A']                 # [B,S,Nx,Nx]
            AinvT = cache['A_inv_T']           # [B,S,Nx,Nx]
            Omega = cache['Omega']             # [B,S,Nx,Nx]
            phi   = cache['phi']               # [B,T]
            dA_dK = cache['dA_dK_lt']          # [B,S,Lt]

            B = x.size(0)
            Pseg = T*(1 + Nx + Lt)

            # map sample weights -> [B,Nx]
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_bN = x.new_ones(B, Nx)
            else:
                w = torch.as_tensor(w_raw, device=x.device, dtype=x.dtype)
                if   w.ndim == 1:                              w_bN = w[:, None].expand(B, Nx)
                elif w.ndim == 2:
                    if   w.size(1) == 1:                      w_bN = w[:, :1].expand(B, Nx)
                    elif w.size(1) == Nx:                     w_bN = w
                    else:                                     w_bN = w.mean(dim=1, keepdim=True).expand(B, Nx)
                else:
                    if w.size(-1) == Nx:                      w_bN = w.reshape(B, -1, Nx).mean(dim=1)
                    else:                                     w_bN = x.new_ones(B, Nx)

            # common intermediates
            factor = alpha * G                                 # [B,S]
            M2     = factor.pow(2)                             # [B,S]
            h      = (factor.unsqueeze(-1) * v).sum(dim=1)     # [B,Nx]
            AT     = A.transpose(-1, -2)
            u      = torch.einsum('bsij,bsj->bsi', AT, xb)     # [B,S,Nx]
            phi2   = phi.pow(2)                                 # [B,T]

            # ---------- a-block (per time coefficient) ----------
            za = factor.unsqueeze(-1) * v - alpha[:, :, None] * h[:, None, :]  # [B,S,Nx]
            diag_a = torch.einsum('bn,bsn,br->sr', w_bN, za.pow(2), phi2)      # [S,T]

            # ---------- b-block ----------
            Svv   = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                  # [B,S]
            termA = v.pow(2) * Svv.unsqueeze(-1)                               # [B,S,Nx]
            z     = w_bN[:, None, :] * v                                       # [B,S,Nx]
            tB    = torch.einsum('bsnj,bsn->bsj', Omega, z)                    # [B,S,Nx]
            termB = 2.0 * v * tB                                               # [B,S,Nx]
            termC = torch.einsum('bn,bsnj,bsnj->bsj', w_bN, Omega, Omega)      # [B,S,Nx]
            base_b= M2.unsqueeze(-1) * (termA - termB + termC)                 # [B,S,Nx]
            diag_b= torch.einsum('bsn,br->snr', base_b, phi2)                  # [S,Nx,T]

            # ---------- K-block (with chain^2 on diag) ----------
            y     = xb
            outer = y.unsqueeze(-1) * y.unsqueeze(-2)                           # [B,S,Nx,Nx]
            Tm    = AinvT - torch.einsum('bsij,bsjk->bsik', outer, A)           # [B,S,Nx,Nx]

            Svv2  = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                   # [B,S]
            wv_i  = w_bN[:, None, :] * v                                        # [B,S,Nx]
            t3v   = torch.einsum('bsn,bsnj->bsj', wv_i, A)                      # [B,S,Nx]
            A_bs  = A
            w_i   = w_bN[:, None, :, None].expand(B, S, Nx, Nx)                 # [B,S,Nx,Nx]

            term1 = Tm.pow(2) * Svv2.unsqueeze(-1).unsqueeze(-1)                # [B,S,Nx,Nx]
            term2 = 2.0 * Tm * (u.unsqueeze(2) * wv_i.unsqueeze(-1))            # [B,S,Nx,Nx]
            term3 = 2.0 * Tm * (y.unsqueeze(-1) * t3v.unsqueeze(2))             # [B,S,Nx,Nx]
            term4 = (u.pow(2).unsqueeze(2).expand(-1,-1,Nx,-1)) * w_i           # [B,S,Nx,Nx]
            term5 = 2.0 * u.unsqueeze(2) * y.unsqueeze(-1) * w_i * A_bs         # [B,S,Nx,Nx]
            Ajc2  = torch.einsum('bn,bsnj,bsnj->bsj', w_bN, A_bs, A_bs)         # [B,S,Nx]
            term6 = y.pow(2).unsqueeze(-1) * Ajc2.unsqueeze(2)                  # [B,S,Nx,Nx]

            sumN  = term1 + term2 + term3 + term4 + term5 + term6               # [B,S,Nx,Nx]
            baseK = (M2.unsqueeze(-1).unsqueeze(-1) * sumN)                      # [B,S,Nx,Nx]
            baseK_lt = baseK[:, :, tri[0], tri[1]] * dA_dK.pow(2)               # [B,S,Lt]
            diag_K = torch.einsum('bsl,br->slr', baseK_lt, phi2)                # [S,Lt,T]

            # ---------- pack [a(T) | b(Nx*T) | K(Lt*T)] ----------
            diag = torch.cat([
                diag_a.view(S, T),
                diag_b.view(S, Nx*T),
                diag_K.view(S, Lt*T)
            ], dim=1)

            return diag.view(1, S*Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Input‑Hessian map (∂²f/∂x²) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for input-Hessian map: (J_{∂²f/∂x²,θ} · v)  [B,O,Nx,Nx]/[B,Nx,Nx]
    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        import torch
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']

            alpha = cache['alpha']      # [B,S]
            G     = cache['G']          # [B,S]
            xb    = cache['xb']         # [B,S,Nx]
            Sxb   = cache['Sxb']        # [B,S,Nx]
            A     = cache['A']          # [B,S,Nx,Nx]
            A_invT= cache['A_inv_T']    # [B,S,Nx,Nx]
            Omega = cache['Omega']      # [B,S,Nx,Nx]
            phi   = cache['phi']        # [B,T]
            dA_dK = cache['dA_dK_lt']   # [B,S,Lt]  (diag chain, 1 on off-diag)

            B = G.size(0)
            Pseg = T * (1 + Nx + Lt)

            # ----- unpack v: [S*Pseg] -> (v_a [S,T], v_b [S,Nx,T], v_K [S,Lt,T]) -----
            v_flat = v.to(G).reshape(-1)
            assert v_flat.numel() == S * Pseg, "incompatible v length for (S,T,Nx,Lt)"
            v_seg = v_flat.view(S, Pseg)
            o = 0
            v_a = v_seg[:, o:o+T];                     o += T                 # [S,T]
            v_b = v_seg[:, o:o+Nx*T].view(S, Nx, T);   o += Nx*T              # [S,Nx,T]
            v_K = v_seg[:, o:o+Lt*T].view(S, Lt, T)                            # [S,Lt,T]

            # ----- common terms ------------------------------------------------------
            Tmat  = torch.einsum('bsi,bsj->bsij', Sxb, Sxb) - Omega            # [B,S,Nx,Nx]
            factor= alpha * G                                                  # [B,S]

            # ========================================================================
            # a-block : δα_bs = α_bs(⟨v_a[s,:],φ_b⟩ - Σ_j α_bj⟨v_a[j,:],φ_b⟩)
            # ========================================================================
            va_phi = torch.einsum('sr,br->bs', v_a, phi)                       # [B,S]
            t_a1   = torch.einsum('bs,bsij->bij', factor * va_phi, Tmat)       # Σ_s αG⟨v_a,φ⟩ T
            alpha_dot_va = torch.einsum('bs,bs->b', alpha, va_phi)             # [B]
            Htot  = torch.einsum('bs,bsij->bij', factor, Tmat)                 # Σ_s αG T
            t_a   = t_a1 - alpha_dot_va[:, None, None] * Htot                  # [B,Nx,Nx]

            # ========================================================================
            # b-block : δb_bs = Σ_r φ_br v_b[s,:,r]
            # ========================================================================
            vb_bar = torch.einsum('snr,br->bsn', v_b, phi)                     # [B,S,Nx]
            sdot   = (Sxb * vb_bar).sum(-1)                                    # [B,S]
            t_b1   = torch.einsum('bs,bsij->bij', factor * sdot, Tmat)
            vOm    = torch.einsum('bsij,bsj->bsi', Omega, vb_bar)              # [B,S,Nx]
            t_b2   = - ( torch.einsum('bs,bsi,bsj->bij', factor, vOm, Sxb)
                    + torch.einsum('bs,bsi,bsj->bij', factor, Sxb, vOm) )
            t_b    = t_b1 + t_b2

            # ========================================================================
            # K/A-block (lower-tri with Softplus diag chain and time basis)
            # δA_lt[b,s,l] = (Σ_r φ_br v_K[s,l,r]) * dA_dK[b,s,l]
            # ========================================================================
            dA_lt = torch.einsum('slr,br->bsl', v_K, phi) * dA_dK              # [B,S,Lt]
            dA    = torch.zeros(B, S, Nx, Nx, dtype=G.dtype, device=G.device)
            dA[:, :, tri[0], tri[1]] = dA_lt

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                         # [B,S,Nx,Nx]
            Tg    = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)         # [B,S,Nx,Nx]
            dG    = G * torch.einsum('bsij,bsij->bs', Tg, dA)                  # [B,S]
            t_kG  = torch.einsum('bs,bsij->bij', alpha * dG, Tmat)

            At, dAt = A.transpose(-1, -2), dA.transpose(-1, -2)
            DO    = (torch.einsum('bsik,bskj->bsij', dA,  At) +
                    torch.einsum('bsik,bskj->bsij', A,   dAt))
            dSxb  = torch.einsum('bsij,bsj->bsi', DO, xb)                      # [B,S,Nx]
            dT    = ( torch.einsum('bsi,bsj->bsij', dSxb, Sxb)
                    + torch.einsum('bsi,bsj->bsij', Sxb,  dSxb)
                    - DO )
            t_kT  = torch.einsum('bs,bsij->bij', factor, dT)

            out = t_a + t_b + t_kG + t_kT
            out = 0.5 * (out + out.transpose(-1, -2))
            if out_dim is not None:
                assert out_dim == 0, f"P_Cond_Model has O=1, but out_dim={out_dim}"
                return out                                    # [B,Nx,Nx]
            return out.unsqueeze(1)                           # [B,1,Nx,Nx]

    # Param VJP for input-Hessian map: (J_{∂²f/∂x²,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        """
        VJP over θ packed per segment as [ a(T) | b(Nx*T) | K_lower(Lt*T) ].
        """
        import torch
        with torch.no_grad():
            Nx, S, _Lt, _T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']

            alpha = cache['alpha']      # [B,S]
            G     = cache['G']          # [B,S]
            xb    = cache['xb']         # [B,S,Nx]
            Sxb   = cache['Sxb']        # [B,S,Nx]
            Omega = cache['Omega']      # [B,S,Nx,Nx]
            A     = cache['A']          # [B,S,Nx,Nx]
            AinvT = cache['A_inv_T']    # [B,S,Nx,Nx]
            phi   = cache['phi']        # [B,T]
            dA_dK = cache['dA_dK_lt']   # [B,S,Lt]

            B = G.size(0)

            # ----- normalise w to [B,Nx,Nx] & symmetrise -----------------------------
            w = w.to(G)
            if w.ndim == 4:
                w = w.view(B, -1, Nx, Nx)[:, 0]
            w = 0.5 * (w + w.transpose(-1, -2))                # [B,Nx,Nx]

            # ========================================================================
            # Contractions with H_k(x) = α_k G_k ( v vᵀ - Ω_k )
            # ========================================================================
            wv      = torch.einsum('bnm,bsm->bsn', w, Sxb)     # [B,S,Nx]
            s1      = (Sxb * wv).sum(dim=-1)                   # [B,S]
            s2      = torch.einsum('bnm,bsmn->bs', w, Omega)   # [B,S]
            c1  = s1 - s2                                      # [B,S]
            c0  = G * c1                                       # [B,S]
            c_tot = torch.einsum('bs,bs->b', alpha, c0)        # [B]

            # ========================================================================
            # a-block (time-basis): ∂/∂a_{s,r} ⟨w,H⟩ = Σ_b φ_br α_bs (c0_bs - c_tot_b)
            # ========================================================================
            Ja_tr = torch.einsum('br,bs,bs->sr', phi, alpha, c0 - c_tot[:, None])  # [S,T]

            # ========================================================================
            # b-block (time-basis): scale base gradient by φ_br and sum over b
            # base: αG [ c1 v  -  Ω((w + wᵀ) v) ]
            # ========================================================================
            wTv     = torch.einsum('bmn,bsm->bsn', w.transpose(-2, -1), Sxb)        # [B,S,Nx]
            # correct axis contraction: (Ω (W v))_i = Σ_j Ω_{i j} (W v)_j
            Omega_wv= torch.einsum('bsij,bsj->bsi', Omega, wv + wTv)                # [B,S,Nx]
            factor   = alpha * G                                                    # [B,S]
            g_b_base = factor[:, :, None] * (c1[:, :, None] * Sxb - Omega_wv)       # [B,S,Nx]
            Jb_tr    = torch.einsum('br,bsn->snr', phi, g_b_base)                   # [S,Nx,T]

            # ========================================================================
            # K/A-block (time-basis + Softplus diag chain)
            # gA = αG [ c1 T + E_sym A ]
            # ========================================================================
            Tmat = AinvT - torch.einsum('bsij,bsjk->bsik', xb.unsqueeze(-1)*xb.unsqueeze(-2), A)  # [B,S,Nx,Nx]
            M    = w + w.transpose(-2, -1)                                          # [B,Nx,Nx]
            uvT  = xb.unsqueeze(-1) * Sxb.unsqueeze(-2)                              # [B,S,Nx,Nx]
            GΩ_s1= torch.einsum('bsij,bjn->bsin', uvT, M)                            # [B,S,Nx,Nx]
            GΩ_s2= w.transpose(-2, -1)[:, None, :, :].expand(B, S, Nx, Nx)          # [B,S,Nx,Nx]
            E_sym= GΩ_s1 - GΩ_s2
            E_sym= E_sym + E_sym.transpose(-1, -2)
            EA   = torch.einsum('bsij,bsjk->bsik', E_sym, A)                         # [B,S,Nx,Nx]
            gA   = factor[:, :, None, None] * (c1[:, :, None, None] * Tmat + EA)     # [B,S,Nx,Nx]

            gA_lt = gA[:, :, tri[0], tri[1]] * dA_dK                                 # [B,S,Lt]
            JK_tr = torch.einsum('br,bsl->slr', phi, gA_lt)                          # [S,Lt,T]

            # ----- pack to (1, S*Pseg) in [a(T)|b(Nx*T)|K(Lt*T)] order --------------
            parts = []
            for s in range(S):
                parts.append(torch.cat([
                    Ja_tr[s].reshape(-1),          # T
                    Jb_tr[s].reshape(-1),          # Nx*T  (T is innermost)
                    JK_tr[s].reshape(-1),          # Lt*T  (T is innermost)
                ]))
            return torch.cat(parts).reshape(1, -1).to(self.dtype).contiguous()

    # Gauss–Newton/LM Hessian in θ for input-Hessian map: JᵀJ  [O,P,P]/[1,P,P]
    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        GN Hessian for the input‑Hessian map of P_Cond_Model:
            H(x,t) = sum_s α_bs G_bs [ v_bs v_bs^T - Ω_bs ],  v_bs = Ω_bs (x_b - b_s(t)).
        Returns (1, S*Pseg, S*Pseg) with Pseg = T*(1 + Nx + Lt), packing
            [ a(T) | b(Nx,T) | K_lower(Lt,T) ] per segment.
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']
            alpha, G = cache['alpha'], cache['G']                   # [B,S], [B,S]
            xb, Sxb = cache['xb'], cache['Sxb']                     # [B,S,Nx], [B,S,Nx]
            A, A_invT = cache['A'], cache['A_inv_T']                # [B,S,Nx,Nx], [B,S,Nx,Nx]
            Omega = cache['Omega']                                   # [B,S,Nx,Nx]
            phi = cache['phi']                                       # [B,T]
            dA_dK_lt = cache['dA_dK_lt']                             # [B,S,Lt]
            B = G.size(0)
            O_proc = 1
            Pseg = T * (1 + Nx + Lt)

            # per-sample component Hessian kernel
            w_s = alpha * G                                          # [B,S]
            T_mat = torch.einsum('bsi,bsj->bsij', Sxb, Sxb) - Omega  # [B,S,Nx,Nx]
            H_mix = torch.einsum('bs,bsij->bij', w_s, T_mat)         # [B,Nx,Nx]

            # --- J_a (wrt logits a_s) base, then time-basis lift -------------------
            J_H_a_base = alpha[..., None, None] * (G[..., None, None] * T_mat - H_mix[:, None, :, :])  # [B,S,Nx,Nx]
            J_a = J_H_a_base.unsqueeze(-1) * phi[:, None, None, None, :]          # [B,S,Nx,Nx,T]
            # reorder to [B,1,Nx,Nx,S,T]
            J_a = J_a.permute(0, 2, 3, 1, 4).contiguous().unsqueeze(1)            # [B,1,Nx,Nx,S,T]

            # --- J_b (wrt means) base, then time-basis lift ------------------------
            u = Sxb  # [B,S,Nx]
            term1 = u.unsqueeze(-2).unsqueeze(-2) * T_mat.unsqueeze(-1)          # [B,S,Nx,Nx,Nx]
            Om_mp = Omega.unsqueeze(3)                                            # [B,S,Nx,1,Nx]
            term2 = Om_mp * u.unsqueeze(2).unsqueeze(-1)                          # [B,S,Nx,Nx,Nx]
            Om_pn = Omega.transpose(-2, -1).unsqueeze(2)                          # [B,S,1,Nx,Nx]
            term3 = u.unsqueeze(-1).unsqueeze(-1) * Om_pn                          # [B,S,Nx,Nx,Nx]
            J_H_b_base = w_s.view(B, S, 1, 1, 1) * (term1 - term2 - term3)         # [B,S,Nx,Nx,Nx]
            J_b = J_H_b_base.unsqueeze(-1) * phi[:, None, None, None, None, :]     # [B,S,Nx,Nx,Nx,T]
            # reorder to [B,1,Nx,Nx,S,Nx*T]
            J_b = J_b.permute(0, 2, 3, 1, 4, 5).contiguous()                       # [B,Nx,Nx,S,Nx,T]
            J_b = J_b.view(B, 1, Nx, Nx, S, Nx*T)                                   # [B,1,Nx,Nx,S,Nx*T]

            # --- J_K (wrt lower-tri A) base, then map to K via dA/dK and lift by φ --
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                            # [B,S,Nx,Nx]
            Z_full = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)            # [B,S,Nx,Nx]
            Z_low  = Z_full[:, :, tri[0], tri[1]]                                   # [B,S,Lt]
            J_A_prod  = (w_s[:, :, None] * Z_low).unsqueeze(-2).unsqueeze(-2) * T_mat.unsqueeze(-1)  # [B,S,Nx,Nx,Lt]

            AT = A.transpose(-1, -2)                                               # [B,S,Nx,Nx]
            av = torch.einsum('bsji,bsj->bsi', A, xb)                               # [B,S,Nx] (=A^T (x-b))
            av_sel   = av[:, :, tri[1]]                                             # [B,S,Lt]
            A_col_q  = A[:, :, :, tri[1]]                                           # [B,S,Nx,Lt]
            AT_row_q = AT[:, :, tri[1], :].permute(0,1,3,2).contiguous()            # [B,S,Nx,Lt]
            eye = torch.eye(Nx, dtype=A.dtype, device=A.device)                     # [Nx,Nx]
            E_onehot = eye[:, tri[0]]                                               # [Nx,Lt]

            s1_t1 = av_sel[..., None, :] * E_onehot[None, None, :, :]               # [B,S,Nx,Lt]
            v_p   = xb[:, :, tri[0]]                                                # [B,S,Lt]
            s1_t2 = A_col_q * v_p.unsqueeze(-2)                                     # [B,S,Nx,Lt]
            s1 = s1_t1 + s1_t2                                                      # [B,S,Nx,Lt]

            s1_uT = s1.unsqueeze(-2) * u[:, :, None, :, None]                       # [B,S,Nx,Nx,Lt]
            u_s1T = u[:, :, :, None, None] * s1.unsqueeze(-3)                       # [B,S,Nx,Nx,Lt]
            termE = E_onehot[None, None, :, None, :] * AT_row_q.unsqueeze(2)        # [B,S,Nx,Nx,Lt]
            termF = A_col_q.unsqueeze(2) * E_onehot[None, None, None, :, :]         # [B,S,Nx,Nx,Lt]
            J_A_chain = w_s.view(B, S, 1, 1, 1) * (s1_uT + u_s1T - (termE + termF)) # [B,S,Nx,Nx,Lt]
            J_H_K_base = J_A_prod + J_A_chain                                       # [B,S,Nx,Nx,Lt]

            # map to raw K via chain on diag & lift by φ
            J_K = (J_H_K_base * dA_dK_lt[:, :, None, None, :]).unsqueeze(-1) * phi[:, None, None, None, None, :]  # [B,S,Nx,Nx,Lt,T]
            # reorder to [B,1,Nx,Nx,S,Lt*T]
            J_K = J_K.permute(0, 2, 3, 1, 4, 5).contiguous()                        # [B,Nx,Nx,S,Lt,T]
            J_K = J_K.view(B, 1, Nx, Nx, S, Lt*T)                                   # [B,1,Nx,Nx,S,Lt*T]
            J_seg  = torch.cat([J_a, J_b, J_K], dim=-1)                             # [B,1,Nx,Nx,S,Pseg]
            J_flat = J_seg.view(B, O_proc, Nx, Nx, S * Pseg)                        # [B,1,Nx,Nx,SP]

            # ---- weights  w[b,o,m,n] → [B,1,Nx,Nx] ---------------------------------
            sw = cache.get('sample_weights', None)
            if sw is None:
                w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                 w_bomn = w[:, None, None, None].expand(B, O_proc, Nx, Nx)
                elif w.ndim == 2:
                    if   w.size(1) == O_proc:     w_bomn = w[:, :O_proc].unsqueeze(-1).unsqueeze(-1).expand(B, O_proc, Nx, Nx)
                    elif w.size(1) == Nx:         w_bomn = w[:, None, :, None].expand(B, O_proc, Nx, Nx)
                    else:                          w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
                elif w.ndim == 3:
                    if   w.size(1) == O_proc and w.size(2) == Nx:  w_bomn = w[:, :O_proc, :].unsqueeze(-1).expand(B, O_proc, Nx, Nx)
                    elif w.size(1) == Nx and w.size(2) == Nx:      w_bomn = w[:, None, :, :].expand(B, O_proc, Nx, Nx)
                    else:                                          w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
                elif w.ndim == 4 and w.shape[:3] == (B, O_proc, Nx) and w.size(3) == Nx:
                    w_bomn = w
                else:
                    w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)

            H = torch.einsum('bomn, bomni, bomnj -> oij', w_bomn, J_flat, J_flat)   # [1, SP, SP]
            return H.to(self.dtype).contiguous()

    # Diagonal of Gauss–Newton/LM Hessian in θ for input-Hessian map  [O,P]/[1,P]
    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the GN Hessian for the **Hessian model** of P_Cond_Model.
        Returns (1, S*Pseg) with Pseg = T*(1 + Nx + Lt); packing:
            [ a(T) | b(Nx,T) | K_lower(Lt,T) ] per segment.
        """
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']
            alpha, G = cache['alpha'], cache['G']                   # [B,S], [B,S]
            xb, u = cache['xb'], cache['Sxb']                       # [B,S,Nx], [B,S,Nx]
            A, A_invT = cache['A'], cache['A_inv_T']                # [B,S,Nx,Nx], [B,S,Nx,Nx]
            Omega = cache['Omega']                                   # [B,S,Nx,Nx]
            phi = cache['phi']                                       # [B,T]
            dA_dK_lt = cache['dA_dK_lt']                             # [B,S,Lt]
            B = G.size(0)
            Pseg = T * (1 + Nx + Lt)

            # weights → [B,Nx,Nx]
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_bij = G.new_ones(B, Nx, Nx)
            else:
                w = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if   w.ndim == 1:                      w_bij = w[:, None, None].expand(B, Nx, Nx)
                elif w.ndim == 2:
                    if   w.size(1) == 1:               w_bij = w[:, :1].expand(B, 1).unsqueeze(-1).unsqueeze(-1).expand(B, Nx, Nx)
                    elif w.size(1) == Nx:              w_bij = w[:, :, None].expand(B, Nx, Nx)
                    else:                               w_bij = w[:, :1].expand(B, 1).unsqueeze(-1).unsqueeze(-1).expand(B, Nx, Nx)
                elif w.ndim == 3 and w.shape == (B, Nx, Nx):
                    w_bij = w
                elif w.ndim == 3 and w.size(1) == 1 and w.size(2) == Nx:
                    w_bij = w[:, 0, :][:, None, :].expand(B, Nx, Nx)
                elif w.ndim == 3 and w.size(1) == Nx and w.size(2) == 1:
                    w_bij = w[:, :, 0][:, :, None].expand(B, Nx, Nx)
                else:
                    w_bij = G.new_ones(B, Nx, Nx)

            phi_sq = phi * phi  # [B,T]

            # component kernel and mixture Hessian
            w_s = alpha * G                                          # [B,S]
            T_mat = torch.einsum('bsi,bsj->bsij', u, u) - Omega      # [B,S,Nx,Nx]
            H_mix = torch.einsum('bs,bsij->bij', w_s, T_mat)         # [B,Nx,Nx]

            # ---- a-block diag: Σ_b φ^2 · ||∂H/∂η_s||_W^2 ----------------------------
            dH_da = alpha[..., None, None] * (G[..., None, None] * T_mat - H_mix[:, None, :, :])  # [B,S,Nx,Nx]
            base_a = (w_bij[:, None, :, :] * dH_da.pow(2)).sum(dim=(2, 3))                       # [B,S]
            diag_a = torch.einsum('br,bs->sr', phi_sq, base_a)                                    # [S,T]

            # ---- b-block diag: Σ_b φ^2 · ||∂H/∂b_{s,p}||_W^2 --------------------------------
            term1 = u.unsqueeze(-2).unsqueeze(-2) * T_mat.unsqueeze(-1)         # [B,S,Nx,Nx,Nx]
            Om_mp = Omega.unsqueeze(3)                                          # [B,S,Nx,1,Nx]
            term2 = Om_mp * u.unsqueeze(2).unsqueeze(-1)                        # [B,S,Nx,Nx,Nx]
            Om_pn = Omega.transpose(-2, -1).unsqueeze(2)                        # [B,S,1,Nx,Nx]
            term3 = u.unsqueeze(-1).unsqueeze(-1) * Om_pn                       # [B,S,Nx,Nx,Nx]
            dH_db = (w_s.view(B, S, 1, 1, 1) * (term1 - term2 - term3))         # [B,S,Nx,Nx,Nx]
            base_b = (w_bij.view(B, 1, Nx, Nx, 1) * dH_db.pow(2)).sum(dim=(2, 3))   # [B,S,Nx]
            diag_b = torch.einsum('br,bsp->spr', phi_sq, base_b)                 # [S,Nx,T]

            # ---- K-block diag (lower-tri): Σ_b φ^2 · (dA/dK)^2 · ||∂H/∂A_{lt}||_W^2 ----------
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                          # [B,S,Nx,Nx]
            Z_full = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)          # [B,S,Nx,Nx]
            AT = A.transpose(-1, -2)                                             # [B,S,Nx,Nx]
            av = torch.einsum('bsji,bsj->bsi', A, xb)                             # [B,S,Nx]
            torch.eye(Nx, dtype=A.dtype, device=A.device)

            base_K = G.new_zeros(B, S, Lt)
            p_all, q_all = tri[0], tri[1]
            # chunk Lt to cap memory
            chunk_k = max(1, 32768 // max(1, Nx * Nx))
            for t0 in range(0, Lt, chunk_k):
                t1 = min(Lt, t0 + chunk_k); t1 - t0
                p_idx, q_idx = p_all[t0:t1], q_all[t0:t1]

                Z_low = Z_full[:, :, p_idx, q_idx]                              # [B,S,Tn]
                J_A_prod = (w_s[:, :, None] * Z_low).unsqueeze(-2).unsqueeze(-2) * T_mat.unsqueeze(-1)  # [B,S,Nx,Nx,Tn]

                A_col_q  = A[:, :, :, q_idx]                                    # [B,S,Nx,Tn]
                AT_row_q = AT[:, :, q_idx, :].permute(0,1,3,2).contiguous()     # [B,S,Nx,Tn]
                av_sel   = av[:, :, q_idx]                                      # [B,S,Tn]
                v_p      = xb[:, :, p_idx]                                      # [B,S,Tn]
                Ei = F.one_hot(p_idx, num_classes=Nx).to(A.dtype).t()           # [Nx,Tn]

                s1_t1 = av_sel[..., None, :] * Ei[None, None, :, :]             # [B,S,Nx,Tn]
                s1_t2 = A_col_q * v_p.unsqueeze(-2)                             # [B,S,Nx,Tn]
                s1 = s1_t1 + s1_t2                                              # [B,S,Nx,Tn]

                s1_uT = s1.unsqueeze(-2) * u[:, :, None, :, None]               # [B,S,Nx,Nx,Tn]
                u_s1T = u[:, :, :, None, None] * s1.unsqueeze(-3)               # [B,S,Nx,Nx,Tn]
                termE = Ei[None, None, :, None, :] * AT_row_q.unsqueeze(2)      # [B,S,Nx,Nx,Tn]
                termF = A_col_q.unsqueeze(2) * Ei[None, None, None, :, :]       # [B,S,Nx,Nx,Tn]
                J_A_chain = w_s.view(B, S, 1, 1, 1) * (s1_uT + u_s1T - (termE + termF))  # [B,S,Nx,Nx,Tn]

                J_A = J_A_prod + J_A_chain                                      # [B,S,Nx,Nx,Tn]

                dAk2 = dA_dK_lt[:, :, t0:t1].pow(2)                              # [B,S,Tn]
                base_K[:, :, t0:t1] = (w_bij.view(B,1,Nx,Nx,1) * J_A.pow(2) * dAk2.unsqueeze(2).unsqueeze(2)).sum(dim=(2,3))

            diag_K = torch.einsum('br,bsl->slr', phi_sq, base_K)                 # [S,Lt,T]

            # ---- pack per segment: [a(T) | b(Nx,T) | K(Lt,T)] -----------------------
            diag = torch.cat([
                diag_a,                                  # [S,T]
                diag_b.reshape(S, Nx*T),                 # [S,Nx*T]
                diag_K.reshape(S, Lt*T)                  # [S,Lt*T]
            ], dim=1)
            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Laplacian / trace(∂²f/∂x²) family (Note: grad_grad_trace == Laplacian):
    # ------------------------------------------------------------------

    # Laplacian (trace of input Hessian) of f from cache: tr_x(∂²f/∂x²)  [B,O]/[B]
    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        """
        Laplacian Δf(x,t) using cached tensors for the time-conditioned model.

            Δf(x,t) = Σ_s α_{b,s} G_{b,s} [ ||Ω_{b,s} (x_b - b_{b,s})||² - tr(Ω_{b,s}) ].

        Returns:
            (B,1) if out_dim is None; else (B,)
        """
        with torch.no_grad():
            alpha = cache['alpha']            # [B,S]
            G     = cache['G']                # [B,S]
            Sxb   = cache['Sxb']              # [B,S,Nx] = Ω(x-b)
            Omega = cache['Omega']            # [B,S,Nx,Nx]

            # ||Ω(x-b)||^2 per batch & segment
            norm_Sxb2 = (Sxb * Sxb).sum(dim=-1)                    # [B,S]

            # tr(Ω) per batch & segment
            tr_Omega = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B,S]

            # Laplacian
            factor = alpha * G                                     # [B,S]
            L = (factor * (norm_Sxb2 - tr_Omega)).sum(dim=1)       # [B]
            L = L.unsqueeze(1).to(self.dtype).contiguous()         # [B,1]
            return L if out_dim is None else L[:, 0]

    # Param JVP for Laplacian: (J_{tr H,θ} · v)  [B,O]/[B]
    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        JVP of the x-Hessian's trace with respect to parameters, via the existing H-JVP.
        Delegates to grad_grad_analytic_jvp_from_cache and then traces over (Nx,Nx).
        """
        Hv = self.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)
        if Hv.dim() == 3:
            # Single-output mode (out_dim specified): Hv is (B,Nx,Nx)
            return Hv.diagonal(dim1=-2, dim2=-1).sum(-1)           # (B,)
        elif Hv.dim() == 4:
            # Multi-output style: (B,1,Nx,Nx) for this model
            return Hv.diagonal(dim1=-2, dim2=-1).sum(-1)           # (B,1)
        else:
            raise RuntimeError("Unexpected shape from grad_grad_analytic_jvp_from_cache")

    # Param VJP for Laplacian: (J_{tr H,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_trace_analytic_vjp_from_cache(self, cache, a, out_dim=None):
        """
        VJP of the x-Hessian's trace with respect to parameters.
        Builds W = a·I_Nx and calls the Hessian VJP.
        """
        Nx = cache["Nx"]
        a2d = a if a.dim() == 2 else a.unsqueeze(-1)              # ensure (B,1)
        I  = torch.eye(Nx, dtype=a2d.dtype, device=a2d.device)     # (Nx,Nx)
        W  = a2d[..., None, None] * I                              # (B,1,Nx,Nx)
        return self.grad_grad_analytic_vjp_from_cache(cache, W.squeeze(1), out_dim=out_dim)

    # Gauss–Newton/LM Hessian in θ for Laplacian: J_{tr H,θ}ᵀ J_{tr H,θ}  [O,P,P]/[1,P,P]
    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Gauss-Newton Hessian for the Hessian trace (time-conditioned).
        Packing per active segment: [a(T) | b(Nx*T) | K_lower(Lt*T)].
        Returns (1, S*Pseg, S*Pseg).
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']
            alpha = cache['alpha']      # [B,S]
            G     = cache['G']          # [B,S]
            xb    = cache['xb']         # [B,S,Nx]
            Sxb   = cache['Sxb']        # [B,S,Nx]
            A     = cache['A']          # [B,S,Nx,Nx]
            A_invT= cache['A_inv_T']    # [B,S,Nx,Nx]
            Omega = cache['Omega']      # [B,S,Nx,Nx]
            phi   = cache['phi']        # [B,T]
            dA_dK_lt = cache['dA_dK_lt']# [B,S,Lt]

            B = G.size(0)
            Pseg = T * (1 + Nx + Lt)

            # ----- Laplacian pieces: Q_b,s = ||Ω (x-b)||^2 - tr Ω --------------------
            normSxb2 = (Sxb * Sxb).sum(dim=-1)                            # [B,S]
            trOmega  = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1)       # [B,S]
            Q        = normSxb2 - trOmega                                 # [B,S]
            L        = (alpha * G * Q).sum(dim=1, keepdim=True)           # [B,1]

            # ----- Jacobians wrt time-expanded parameters ----------------------------
            # a(T): ∂L/∂a_{s,r} = φ_r · α_s (GQ - L)
            J_a_base = alpha * (G * Q - L)                                # [B,S]
            J_a_T    = J_a_base.unsqueeze(-1) * phi.unsqueeze(1)          # [B,S,T]

            # b(Nx*T): ∂L/∂b_{s,n,r} = φ_r · (αG)[ Q Sxb - 2 Ω Sxb ]
            OSxb  = torch.einsum('bsij,bsj->bsi', Omega, Sxb)             # [B,S,Nx]
            J_b_base = (alpha * G).unsqueeze(-1) * (Q.unsqueeze(-1) * Sxb - 2.0 * OSxb)  # [B,S,Nx]
            J_b_T = J_b_base.unsqueeze(-1) * phi.unsqueeze(1).unsqueeze(1)              # [B,S,Nx,T]

            # K(Lt*T): ∂(GQ)/∂A = G[ Q T + 2 G_Q A ], map to lower-tri & chain diag, then ×φ
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                   # [B,S,Nx,Nx]
            Tmat  = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)    # [B,S,Nx,Nx]
            GQ_1  = torch.einsum('bsij,bsjk->bsik', Omega, outer)         # [B,S,Nx,Nx]
            GQ_2  = torch.einsum('bsij,bsjk->bsik', outer, Omega)         # [B,S,Nx,Nx]
            I     = torch.eye(Nx, dtype=A.dtype, device=A.device).expand(B, S, Nx, Nx)
            G_Q   = GQ_1 + GQ_2 - I                                       # [B,S,Nx,Nx]
            term1 = Q.unsqueeze(-1).unsqueeze(-1) * Tmat                  # [B,S,Nx,Nx]
            term2 = 2.0 * torch.einsum('bsij,bsjk->bsik', G_Q, A)         # [B,S,Nx,Nx]
            J_K_A = (alpha * G).unsqueeze(-1).unsqueeze(-1) * (term1 + term2)          # [B,S,Nx,Nx]
            J_K_lt = J_K_A[:, :, tri[0], tri[1]] * dA_dK_lt               # [B,S,Lt]
            J_K_T  = J_K_lt.unsqueeze(-1) * phi.unsqueeze(1).unsqueeze(1) # [B,S,Lt,T]

            # ----- pack OSTP with time-expansion -------------------------------------
            J_seg  = torch.cat([J_a_T, J_b_T.view(B, S, Nx*T), J_K_T.view(B, S, Lt*T)], dim=2)  # [B,S,Pseg]
            J_flat = J_seg.view(B, 1, S * Pseg)                                                 # [B,1,SP]

            # ----- accumulate H = Σ_b w · JᵀJ ----------------------------------------
            w = cache.get('sample_weights')
            if w is None:
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)                                 # [1,SP,SP]
            else:
                O_tot = cache.get('O', 1)
                w = torch.as_tensor(w, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                        w_eff = w[:, None]                      # [B,1]
                elif w.ndim == 2 and w.size(1) == O_tot: w_eff = w[:, :1]                        # [B,1]
                else:                                    w_eff = w                                # assume [B,1] or [B,O]
                H = torch.einsum('by,byi,byj->yij', w_eff, J_flat, J_flat)                        # [1,SP,SP]

            return H.to(self.dtype).contiguous()

    # Diagonal of Gauss–Newton/LM Hessian in θ for Laplacian  [O,P]/[1,P]
    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss–Newton Hessian for the Hessian trace (time‑conditioned).

        Packing per segment (Pseg = T*(1 + Nx + Lt)):
            [ a(T) , b(Nx*T) , K_lower(Lt*T) ]
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            tri = cache['tri']

            alpha = cache['alpha']      # [B,S]
            G     = cache['G']          # [B,S]
            xb    = cache['xb']         # [B,S,Nx]
            Sxb   = cache['Sxb']        # [B,S,Nx]
            A     = cache['A']          # [B,S,Nx,Nx]
            A_invT= cache['A_inv_T']    # [B,S,Nx,Nx]
            Omega = cache['Omega']      # [B,S,Nx,Nx]
            phi   = cache['phi']        # [B,T]
            dA_dK_lt = cache['dA_dK_lt']# [B,S,Lt]  (Softplus chain on diag, 1 elsewhere)

            B = G.size(0)
            Pseg = T * (1 + Nx + Lt)

            # ------------------------------ weights → w_b [B] ------------------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_b = G.new_ones(B)
            else:
                w = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if   w.ndim == 1:            w_b = w
                elif w.ndim == 2:            w_b = w.squeeze(-1) if w.size(1) == 1 else w.mean(dim=1)
                else:                         w_b = w.view(B, -1).mean(dim=1)

            # ---------------------- Laplacian pieces per (b,s) ----------------------
            trOmega   = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1)     # [B,S]
            Sxb_norm2 = (Sxb * Sxb).sum(dim=-1)                           # [B,S]
            L         = Sxb_norm2 - trOmega                               # [B,S]
            u         = G * L                                             # [B,S]
            Ttot      = (alpha * u).sum(dim=1)                            # [B]
            factor    = alpha * G                                         # [B,S]  = α ⊙ G
            phi2      = phi * phi                                         # [B,T]

            # ----------------------------- a(T)-block ------------------------------
            # ∂T/∂a_{s,r} = φ_r · α_s (u_s - Ttot)
            base_a = alpha * (u - Ttot[:, None])                           # [B,S]
            da2    = base_a.pow(2)                                        # [B,S]
            diag_a = torch.einsum('b,bs,br->sr', w_b, da2, phi2)          # [S,T]

            # ----------------------------- b(Nx*T)-block ---------------------------
            # ∂T/∂b_{s,n} = α_s G_s [ L_s · Sxb_{s,n} - 2 · (Ω_s Sxb_s)_n ]
            S2xb  = torch.einsum('bsij,bsj->bsi', Omega, Sxb)             # [B,S,Nx]
            db_base = factor.unsqueeze(-1) * (L.unsqueeze(-1) * Sxb - 2.0 * S2xb)  # [B,S,Nx]
            db2     = db_base.pow(2)                                               # [B,S,Nx]
            diag_b  = torch.einsum('b,bsn,br->snr', w_b, db2, phi2)                # [S,Nx,T]

            # ----------------------------- K(Lt*T)-block ---------------------------
            # ∂T/∂A = αG [ L · (A^{-T} - X A) + 2(ΩX + XΩ - I)A ],  X=(x-b)(x-b)^T
            outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)                  # [B,S,Nx,Nx] = X
            Tmat   = A_invT - torch.einsum('bsij,bsjk->bsik', outer, A)  # [B,S,Nx,Nx]
            I      = torch.eye(Nx, dtype=A.dtype, device=A.device).view(1,1,Nx,Nx)
            Z1     = torch.einsum('bsij,bsjk->bsik', Omega, outer)       # [B,S,Nx,Nx] = ΩX
            Z2     = torch.einsum('bsij,bsjk->bsik', outer, Omega)       # [B,S,Nx,Nx] = XΩ
            ZA     = torch.einsum('bsij,bsjk->bsik', (Z1 + Z2 - I), A)   # [B,S,Nx,Nx]
            gA_mat = factor.view(B,S,1,1) * (L.view(B,S,1,1) * Tmat + 2.0 * ZA)     # [B,S,Nx,Nx]
            gA_lt  = gA_mat[:, :, tri[0], tri[1]]                                    # [B,S,Lt]
            gK_eff = gA_lt * dA_dK_lt                                               # chain for Softplus diag
            gK2    = gK_eff.pow(2)                                                  # [B,S,Lt]
            diag_K = torch.einsum('b,bsl,br->slr', w_b, gK2, phi2)                  # [S,Lt,T]

            # --------------------------- pack & return ---------------------------
            out = torch.cat([
                diag_a.reshape(S, T),
                diag_b.reshape(S, Nx*T),
                diag_K.reshape(S, Lt*T)
            ], dim=1)  # [S, Pseg]

            return out.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Time derivative family:
    # ------------------------------------------------------------------

    # First derivative wrt time: ∂f/∂t  [B,1]
    def tgrad(self, x, t):
        with torch.no_grad():
            B, Nx, S, T = x.shape[0], self.Nx_size, self.num_segments, self.T
            t = torch.as_tensor(t, device=self.device, dtype=self.dtype).reshape(-1,1)
            tau = (t - self.t_center)/max(self.t_scale, 1e-12)
            if T == 1:
                phi  = torch.ones(B,1, device=self.device, dtype=self.dtype)
                dphi = torch.zeros_like(phi)
            else:
                p = torch.arange(T, device=self.device, dtype=self.dtype).view(1,-1)
                phi  = tau**p
                dphi = (p * (tau**torch.clamp(p-1, min=0))) / max(self.t_scale, 1e-12)
                dphi[:,0] = 0.0

            a_p, b_p, c_p, K_p = self.get_parameters()
            a_coef = torch.stack([ap.view(T) for ap in a_p], dim=0)          # [S,T]
            b_coef = torch.stack([bp.view(Nx,T) for bp in b_p], dim=0)       # [S,Nx,T]
            K_coef = torch.stack([kp.view(self.Lt,T) for kp in K_p], dim=0)  # [S,Lt,T]

            logits  = torch.einsum('bt,st->bs', phi,  a_coef)                # [B,S]
            dlogits = torch.einsum('bt,st->bs', dphi, a_coef)                # [B,S]
            alpha   = torch.softmax(logits, dim=1)                           # [B,S]
            dalpha  = alpha * (dlogits - (alpha*dlogits).sum(1, keepdim=True))

            b_t   = torch.einsum('bt,snt->bsn', phi,  b_coef)                # [B,S,Nx]
            db_dt = torch.einsum('bt,snt->bsn', dphi, b_coef)                # [B,S,Nx]
            K_t   = torch.einsum('bt,slt->bsl', phi,  K_coef)                # [B,S,Lt]
            dK_dt = torch.einsum('bt,slt->bsl', dphi, K_coef)                # [B,S,Lt]

            A_raw    = torch.zeros(B, S, Nx, Nx, dtype=self.dtype, device=self.device)
            dA_raw   = torch.zeros_like(A_raw)
            A_raw[:,  :, self.tri[0], self.tri[1]]  = K_t
            dA_raw[:, :, self.tri[0], self.tri[1]]  = dK_dt

            idx = torch.arange(Nx, device=self.device)
            Adiag_raw = A_raw[:, :, idx, idx]
            Adiag     = torch.nn.functional.softplus(Adiag_raw) + self.eps_diag
            dAdiag    = torch.sigmoid(Adiag_raw) * dA_raw[:, :, idx, idx]
            A  = A_raw.clone();  A[:,  :, idx, idx]  = Adiag
            dA = dA_raw.clone(); dA[:, :, idx, idx]  = dAdiag

            Omega = torch.einsum('bsik,bsjk->bsij', A, A)                     # [B,S,Nx,Nx]
            xb    = x[:, None, :] - b_t                                       # [B,S,Nx]
            Sxb   = torch.einsum('bsij,bsj->bsi', Omega, xb)                  # [B,S,Nx]
            quad  = (xb*Sxb).sum(-1)                                          # [B,S]

            diagA = Adiag.prod(-1)                                            # [B,S]
            G = (self.invsqrt2pi**Nx) * diagA * torch.exp(-0.5*quad)          # [B,S]

            I = torch.eye(Nx, dtype=self.dtype, device=self.device).expand(B,S,Nx,Nx)
            Ainv  = torch.linalg.solve_triangular(A, I, upper=False)
            AinvT = Ainv.transpose(-1,-2).contiguous()
            outer = xb.unsqueeze(-1)*xb.unsqueeze(-2)
            Tmat  = AinvT - torch.einsum('bsij,bsjk->bsik', outer, A)         # [B,S,Nx,Nx]

            term_b = (Sxb*db_dt).sum(-1)                                      # [B,S]
            term_A = torch.einsum('bsij,bsij->bs', Tmat, dA)                  # [B,S]
            dG = G * (term_b + term_A)                                        # [B,S]

            df_dt = (dalpha*G + alpha*dG).sum(1)                              # [B]
            return df_dt.unsqueeze(1)

    # helper: dphi/dt from cached phi (monomial basis in τ = (t-t0)/t_scale)
    def _phi_t_from_phi(self, phi: torch.Tensor) -> torch.Tensor:
        # phi[:,k] = τ^k;  d/dt phi[:,k] = (k/t_scale) * τ^(k-1) = (k/t_scale) * phi[:,k-1]
        B, T = phi.shape
        out = torch.zeros_like(phi)
        if T > 1:
            dtaudt = phi.new_tensor(1.0 / max(self.t_scale, 1e-12))
            k = torch.arange(1, T, device=phi.device, dtype=phi.dtype).view(1, -1)
            out[:, 1:] = dtaudt * k * phi[:, :-1]
        return out

    # core: compute p_t(x,t) from (aC,bC,KC) and cached x/phi/tri
    def _pt_from_params(self, aC, bC, KC, cache):
        # Shapes/const
        dtype = cache['x'].dtype; device = cache['x'].device
        x     = cache['x']                      # [B,Nx]
        phi   = cache['phi']                    # [B,T]
        phi_t = self._phi_t_from_phi(phi)       # [B,T]
        Nx, S, _Lt, _T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
        tri   = cache['tri']
        invsqrt2pi = self.invsqrt2pi

        # ----- time-mixed parameters at t and their first time-derivatives -----
        # logits = phi @ aC^T, alpha = softmax(logits)
        logits = torch.einsum('bt,st->bs', phi,   aC)        # [B,S]
        logits_t = torch.einsum('bt,st->bs', phi_t, aC)      # [B,S]
        alpha = torch.softmax(logits, dim=1)                 # [B,S]
        # alpha_t = alpha ⊙ (logits_t - <alpha, logits_t>)
        at_bar = (alpha * logits_t).sum(dim=1, keepdim=True) # [B,1]
        alpha_t = alpha * (logits_t - at_bar)                # [B,S]

        b_t  = torch.einsum('bt,snt->bsn', phi,   bC)        # [B,S,Nx]
        b_dt = torch.einsum('bt,snt->bsn', phi_t, bC)        # [B,S,Nx]

        K_t  = torch.einsum('bt,slt->bsl', phi,   KC)        # [B,S,Lt]
        K_dt = torch.einsum('bt,slt->bsl', phi_t, KC)        # [B,S,Lt]

        # ----- A, Ω, diag(A), dA/dt (with Softplus chain on diag), Ω_t -----
        A = torch.zeros(x.size(0), S, Nx, Nx, dtype=dtype, device=device)
        A[:, :, tri[0], tri[1]] = K_t
        # softplus makes diag(A) positive; chain for time-derivative uses σ(diag_raw)
        diag_idx = torch.arange(Nx, device=device)
        Ad_raw = A[:, :, diag_idx, diag_idx]
        Ad     = torch.nn.functional.softplus(Ad_raw) + self.eps_diag
        A[:, :, diag_idx, diag_idx] = Ad

        # dA/dK_lt: 1 off-diag; σ(diag_raw) on diag entries
        sig_diag = torch.sigmoid(Ad_raw)
        diag_mask = (tri[0] == tri[1])                      # [Lt]
        lt_diag_idx = torch.nonzero(diag_mask, as_tuple=False).squeeze(-1)
        dA_dK = torch.ones_like(K_t)
        if lt_diag_idx.numel() > 0:
            dA_dK[:, :, lt_diag_idx] = sig_diag

        # dA/dt in lower-tri slots, then scatter to full (lower-tri) matrix
        dA_lt = K_dt * dA_dK
        A_dt = torch.zeros_like(A)
        A_dt[:, :, tri[0], tri[1]] = dA_lt

        A.transpose(-1, -2)
        Omega = torch.einsum('bsik,bsjk->bsij', A, A)       # A Aᵀ
        Omega_dt = torch.einsum('bsik,bsjk->bsij', A_dt, A) + torch.einsum('bsik,bsjk->bsij', A, A_dt)

        # ----- Gaussian pieces -----
        norm = (invsqrt2pi ** Nx) * Ad.prod(dim=-1)         # [B,S]
        xb   = x[:, None, :] - b_t                           # [B,S,Nx]
        Sxb  = torch.einsum('bsij,bsj->bsi', Omega, xb)     # Ω xb  [B,S,Nx]
        quad = (xb * Sxb).sum(dim=-1)                       # [B,S]
        G    = norm * torch.exp(-0.5 * quad)                # [B,S]

        # ----- time derivative of G via: G_t = G * (sum_i A_dt_ii/A_ii - 1/2 quad_t)
        # quad_t = -2 <Sxb, b_dt> + <xb, Ω_t xb>
        term_b = (Sxb * b_dt).sum(dim=-1)                   # [B,S]
        Om_xb  = torch.einsum('bsij,bsj->bsi', Omega_dt, xb)
        term_O = (xb * Om_xb).sum(dim=-1)                   # [B,S]
        quad_t = -2.0 * term_b + term_O

        # sum_i A_dt_ii / A_ii
        Adt = A_dt[:, :, diag_idx, diag_idx]                # [B,S,Nx]
        ratio_sum = (Adt / Ad).sum(dim=-1)                  # [B,S]

        Q = ratio_sum - 0.5 * quad_t                        # [B,S]
        G_t = G * Q                                         # [B,S]

        # ----- assemble p_t = Σ_s (alpha_t * G + alpha * G_t)
        pt = (alpha_t * G + alpha * G_t).sum(dim=1, keepdim=True)  # [B,1]
        return pt

    # Param JVP: J_{p_t}^θ @ v
    def tgrad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
        a_list, b_list, _, K_list = self.get_parameters()
        assert S == len(a_list) == len(b_list) == len(K_list), \
            "P_Time_Model requires all segments active for time-conditioned mixture."
        aC = torch.stack([ap.view(T)     for ap in a_list], dim=0).requires_grad_(True)  # [S,T]
        bC = torch.stack([bp.view(Nx,T)  for bp in b_list], dim=0).requires_grad_(True)  # [S,Nx,T]
        KC = torch.stack([kp.view(Lt,T)  for kp in K_list], dim=0).requires_grad_(True)  # [S,Lt,T]

        # unpack v (TSOP) → (da, db, dK) tangents
        v_flat = v.reshape(-1).to(aC)
        Pseg = T * (1 + Nx + Lt)
        assert v_flat.numel() == S * Pseg, f"Expected v of length {S*Pseg}, got {v_flat.numel()}"
        v_seg = v_flat.view(S, Pseg)
        da = v_seg[:, 0:T]                                  # [S,T]
        db = v_seg[:, T:T+Nx*T].view(S, Nx, T)              # [S,Nx,T]
        dK = v_seg[:, T+Nx*T:].view(S, Lt, T)               # [S,Lt,T]

        def _fn(aC_, bC_, KC_):
            return self._pt_from_params(aC_, bC_, KC_, cache)   # [B,1]

        # Pearlmutter JVP
        _, Jv = torch.func.jvp(_fn, (aC, bC, KC), (da, db, dK))
        return Jv  # [B,1]

    # Param VJP: (J_{p_t}^θ)^T @ w
    def tgrad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        with torch.enable_grad():
            Nx, S, Lt, T = cache['Nx'], cache['S'], cache['Lt'], cache['T']
            # build per-segment coefficient tensors (views into parameters)
            a_list, b_list, _, K_list = self.get_parameters()
            assert S == len(a_list) == len(b_list) == len(K_list), \
                "P_Time_Model requires all segments active for time-conditioned mixture."
            aC = torch.stack([ap.view(T)     for ap in a_list], dim=0)  # [S,T]
            bC = torch.stack([bp.view(Nx,T)  for bp in b_list], dim=0)  # [S,Nx,T]
            KC = torch.stack([kp.view(Lt,T)  for kp in K_list], dim=0)  # [S,Lt,T]
            # ensure grads flow to these coefficient views
            aC = aC.requires_grad_(True); bC = bC.requires_grad_(True); KC = KC.requires_grad_(True)

            pt = self._pt_from_params(aC, bC, KC, cache)               # [B,1]
            w1 = w.view(-1, 1).to(pt)                                   # [B,1]
            s  = (w1 * pt).sum()                                        # scalar

            ga, gb, gk = torch.autograd.grad(s, (aC, bC, KC), retain_graph=False, create_graph=False, allow_unused=False)
            # Pack to TSOP: [a(T) | b(Nx*T) | K(Lt*T)] for each segment, then concat
            Pseg = T * (1 + Nx + Lt)
            parts = []
            for sidx in range(S):
                parts.append(torch.cat([ga[sidx], gb[sidx].reshape(-1), gk[sidx].reshape(-1)]))
            gvec = torch.cat(parts).reshape(1, S * Pseg).to(pt.dtype).contiguous()
            return gvec
