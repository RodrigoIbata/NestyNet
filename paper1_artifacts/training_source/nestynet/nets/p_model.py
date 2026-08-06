# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.


import torch

from ..constants import invsqrt2pi
from .base import Segmented_Base_Model
from .builder import register
from .pdf_canonical import PDFCanonicalMixin


@register
class P_Model(PDFCanonicalMixin, Segmented_Base_Model): # Model for probability density functions
    _flag_overrides = dict(K_Hermitian=True)

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width, a_piece_decay_factor=0.01):
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=seg_width, a_piece_decay_factor=a_piece_decay_factor)  # parent class initialization

        assert Nout_size == 1
        self.invsqrt2pi = invsqrt2pi
        self._anchor_segment = 0  # segment to monitor for drift

    def _canonical_pdf_component_from_moments(self, mu, cov, **kwargs):
        dev, dt = mu.device, mu.dtype
        cov = 0.5 * (cov + cov.T)
        precision = torch.linalg.inv(cov)
        precision = 0.5 * (precision + precision.T) + torch.finfo(dt).eps * torch.eye(self.Nx_size, dtype=dt, device=dev)
        A = torch.linalg.cholesky(precision)
        return {"mu": mu, "A": A}

    def _canonical_pdf_evaluate_components(self, x, segments):
        seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        y = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
        return self.build_cache((x, y), seg_t)["G"]

    def _canonical_pdf_set_segment(self, seg_idx, component, *, refresh=True, update_seed=False):
        tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=component["A"].device)
        self.set_segment_parameters(
            int(seg_idx),
            b=component["mu"],
            K=component["A"][tri[0], tri[1]].reshape(1, -1),
            refresh=refresh,
            update_seed=update_seed,
        )

    # -----------------------------------------------------------------------------------
    # Analytic Gaussian integration helpers:
    #
    # For one component, along x(t) = x0 + v (t - t0),
    #   q(t) = (x(t)-b)^T Ω (x(t)-b)
    #        = a d^2 + 2β d + c,  d=t-t0,
    # where a = v^T Ω v, β = v^T Ω (x0-b), c = (x0-b)^T Ω (x0-b).
    # The integral is a truncated 1D Gaussian factor times the perpendicular
    # Gaussian density.  Mixture weights are then summed exactly.
    # -----------------------------------------------------------------------------------

    def _gather_gaussian_params_for_segments(self, segments, *, device, dtype):
        seg = segments
        if seg is None:
            seg = getattr(self, "_active_segment_indices", None)
        seg_t = self._normalize_segments(seg, device=device)
        Nx = self.Nx_size
        Lt = (Nx * (Nx + 1)) // 2
        tri = torch.tril_indices(Nx, Nx, 0, device=device)

        a_list, b_list, _, K_list = self.get_parameters()
        a_logits_all = torch.stack([ap.view(-1) for ap in a_list], dim=-1).to(device=device, dtype=dtype)  # [1,S_tot]
        alpha_all = torch.softmax(a_logits_all, dim=-1).squeeze(0)                                          # [S_tot]
        alpha = alpha_all.index_select(0, seg_t).contiguous()                                               # [S]

        b_all = torch.stack([bp.view(-1) for bp in b_list], dim=0).to(device=device, dtype=dtype)            # [S_tot,Nx]
        b = b_all.index_select(0, seg_t).view(-1, Nx).contiguous()                                          # [S,Nx]

        K_all = torch.stack([kp.view(-1) for kp in K_list], dim=0).to(device=device, dtype=dtype)            # [S_tot,Lt]
        K_sel = K_all.index_select(0, seg_t)[:, :Lt]
        S = int(seg_t.numel())
        A = torch.zeros(S, Nx, Nx, dtype=dtype, device=device)
        A[:, tri[0], tri[1]] = K_sel
        Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2)).contiguous()
        diagA = A.diagonal(dim1=-2, dim2=-1)
        normal = (self.invsqrt2pi ** Nx) * diagA.abs().prod(dim=-1)
        return alpha, b, A.contiguous(), Omega, normal.contiguous()

    @staticmethod
    def _as_batch_vector(value, B, *, device, dtype, name):
        t = torch.as_tensor(value, device=device, dtype=dtype)
        if t.ndim == 0:
            return t.expand(B)
        t = t.reshape(-1)
        if t.numel() == 1:
            return t.expand(B)
        if t.numel() != B:
            raise ValueError(f"{name} must be scalar or have {B} entries")
        return t

    def _integrate_line_components(self, x0, v, t0, lower, upper, *, segments=None):
        x0 = x0.reshape(-1, self.Nx_size)
        B, Nx = x0.shape
        alpha, b, _, Omega, normal = self._gather_gaussian_params_for_segments(segments, device=x0.device, dtype=x0.dtype)
        S = int(alpha.numel())
        if S == 0:
            return x0.new_zeros(B, 0), alpha

        v = torch.as_tensor(v, device=x0.device, dtype=x0.dtype)
        if v.ndim == 1:
            if v.numel() != Nx:
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            Ov = torch.einsum('sij,j->si', Omega, v)                       # [S,Nx]
            a = torch.einsum('i,si->s', v, Ov).unsqueeze(0).expand(B, S)    # [B,S]
        elif v.ndim == 2:
            if v.shape != (B, Nx):
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            Ov = torch.einsum('sij,bj->bsi', Omega, v)                     # [B,S,Nx]
            a = torch.einsum('bi,bsi->bs', v, Ov)                          # [B,S]
        else:
            raise ValueError("v must have shape (Nx,) or (B,Nx)")

        t0 = self._as_batch_vector(t0, B, device=x0.device, dtype=x0.dtype, name="t0")
        lo = self._as_batch_vector(lower, B, device=x0.device, dtype=x0.dtype, name="lower")
        hi = self._as_batch_vector(upper, B, device=x0.device, dtype=x0.dtype, name="upper")
        dL = (lo - t0).unsqueeze(-1)                                       # [B,1]
        dU = (hi - t0).unsqueeze(-1)                                       # [B,1]
        width = (hi - lo).unsqueeze(-1)                                    # [B,1]

        xb = x0[:, None, :] - b[None, :, :]                                # [B,S,Nx]
        Sxb = torch.einsum('sij,bsj->bsi', Omega, xb)                      # [B,S,Nx]
        c = (xb * Sxb).sum(dim=-1)                                         # [B,S]
        if v.ndim == 1:
            beta = (xb * Ov.unsqueeze(0)).sum(dim=-1)                      # [B,S]
        else:
            beta = (xb * Ov).sum(dim=-1)                                   # [B,S]

        eps = torch.finfo(x0.dtype).tiny ** 0.5
        mask = a.abs() > eps
        a_safe = torch.where(mask, a.abs(), torch.ones_like(a))
        sqrt_a = torch.sqrt(a_safe)
        beta_over_a = beta / a_safe
        c_perp = (c - beta * beta_over_a).clamp_min(0.0)
        zL = sqrt_a * (dL + beta_over_a)
        zU = sqrt_a * (dU + beta_over_a)
        Phi_diff = 0.5 * (torch.erf(zU * (2.0 ** -0.5)) - torch.erf(zL * (2.0 ** -0.5)))
        I_quad = normal.unsqueeze(0) * torch.exp(-0.5 * c_perp) * torch.sqrt(torch.as_tensor(2.0 * torch.pi, dtype=x0.dtype, device=x0.device) / a_safe) * Phi_diff

        G0 = normal.unsqueeze(0) * torch.exp(-0.5 * c)
        I_flat = G0 * width
        I_comp = torch.where(mask, I_quad, I_flat)
        return I_comp.contiguous(), alpha

    def integrate_dim(self, x: torch.Tensor, dim: int, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None):
        x_flat = x.reshape(-1, self.Nx_size)
        B, Nx = x_flat.shape
        dim = int(dim)
        if not (0 <= dim < Nx):
            raise ValueError(f"dim must be in [0,{Nx-1}]")
        v = torch.zeros(Nx, dtype=x_flat.dtype, device=x_flat.device)
        v[dim] = 1.0
        I_comp, alpha = self._integrate_line_components(x_flat, v, x_flat[:, dim], lower, upper, segments=segments)
        I = torch.einsum('s,bs->b', alpha, I_comp).unsqueeze(-1)
        if out_dim is not None:
            if int(out_dim) != 0:
                raise ValueError("P_Model has only out_dim=0")
            return I[:, 0]
        return I.to(self.dtype).contiguous()

    def integrate_line(self, x0: torch.Tensor, v: torch.Tensor, t0, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None, arclength: bool = False):
        x0 = x0.reshape(-1, self.Nx_size)
        B, Nx = x0.shape
        I_comp, alpha = self._integrate_line_components(x0, v, t0, lower, upper, segments=segments)
        I = torch.einsum('s,bs->b', alpha, I_comp).unsqueeze(-1)
        if arclength:
            vv = torch.as_tensor(v, device=x0.device, dtype=x0.dtype)
            if vv.ndim == 1:
                vnorm = torch.linalg.norm(vv).expand(B)
            elif vv.ndim == 2 and vv.shape == (B, Nx):
                vnorm = torch.linalg.norm(vv, dim=1)
            else:
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            I = I * vnorm.unsqueeze(-1)
        if out_dim is not None:
            if int(out_dim) != 0:
                raise ValueError("P_Model has only out_dim=0")
            return I[:, 0]
        return I.to(self.dtype).contiguous()

    def integrate_mapped_axis(self, x: torch.Tensor, coord_map, axis: int, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None):
        from nestynet.coords.maps import AffineMap, ChainMap, IdentityMap, RotateMap

        def _lin(cm, xlike):
            if isinstance(cm, IdentityMap):
                Nx = xlike.shape[-1]
                A = torch.eye(Nx, device=xlike.device, dtype=xlike.dtype)
                b = torch.zeros(Nx, device=xlike.device, dtype=xlike.dtype)
                return A, b
            if isinstance(cm, RotateMap):
                A = cm.R.to(device=xlike.device, dtype=xlike.dtype)
                b = torch.zeros(A.shape[0], device=xlike.device, dtype=xlike.dtype)
                return A, b
            if isinstance(cm, AffineMap):
                Nx = xlike.shape[-1]
                c = 0.0 if cm.center is None else torch.as_tensor(cm.center, device=xlike.device, dtype=xlike.dtype)
                s = 1.0 if cm.scale is None else torch.as_tensor(cm.scale, device=xlike.device, dtype=xlike.dtype)
                if c.ndim == 0:
                    c = c.expand(Nx)
                if s.ndim == 0:
                    s = s.expand(Nx)
                A = torch.diag(1.0 / s)
                b = -(c / s)
                return A, b
            if isinstance(cm, ChainMap):
                A1, b1 = _lin(cm.m1, xlike)
                y = cm.m1.forward(xlike)
                A2, b2 = _lin(cm.m2, y)
                A = A2 @ A1
                b = b1 @ A2.T + b2
                return A, b
            raise TypeError(f"Unsupported coord_map type for integrate_mapped_axis: {type(cm).__name__}")

        x0 = x.reshape(-1, self.Nx_size)
        z0 = coord_map.forward(x0)
        if z0.shape[-1] != x0.shape[-1]:
            raise ValueError("integrate_mapped_axis requires Nz == Nx (square, invertible linear maps)")
        axis = int(axis)
        if not (0 <= axis < z0.shape[-1]):
            raise ValueError(f"axis must be in [0,{z0.shape[-1]-1}]")
        A, _ = _lin(coord_map, x0[:1])
        if A.shape[0] != A.shape[1]:
            raise ValueError("integrate_mapped_axis requires a square linear map")
        invAT = torch.linalg.inv(A.T)
        v = invAT[axis, :]
        t0 = z0[:, axis]
        return self.integrate_line(x0, v, t0, lower, upper, segments=segments, out_dim=out_dim, n_terms=n_terms, arclength=False)


    def build_cache(self, data, segments):
        # Parse (x, y[, y_sigma])
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data; y_sigma = None
            elif len(data) >= 3:
                x, y, y_sigma = data[0], data[1], data[2]
            else:
                raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        else:
            raise TypeError("data must be a tuple/list")

        device, dtype = x.device, x.dtype
        B, Nx = x.shape
        S = len(segments)
        seg_t = torch.as_tensor(segments, device=device, dtype=torch.long)

        # per-segment parameter count (O=1 here)
        Lt   = (Nx * (Nx + 1)) // 2
        Pseg = 1 + Nx + Lt
        tri  = torch.tril_indices(Nx, Nx, offset=0, device=device)

        # ----- parameters (restricted to 'segments'), but compute softmax globally
        a_list, b_list, c_list, K_list = self.get_parameters()

        # a: global softmax over all segments, then gather active ones
        # Each a_list[i] is shape (O,) or (O,1); with O=1 both collapse to 1 scalar.
        a_logits_all = torch.stack([ap.view(-1) for ap in a_list], dim=-1)  # [O, S_tot], O=1
        alpha_all    = torch.softmax(a_logits_all, dim=-1)                  # [1, S_tot]
        alpha        = alpha_all[0].index_select(0, seg_t).contiguous()     # [S]

        # b: gather and view as [S, Nx]
        b_all = torch.stack([bp.view(-1) for bp in b_list], dim=0)          # [S_tot, Nx*O], O=1
        b_sel = b_all.index_select(0, seg_t).view(S, Nx).contiguous()       # [S, Nx]

        # K: gather lower-triangular factors into A, then Ω = A Aᵀ
        K_all = torch.stack([kp.view(-1) for kp in K_list], dim=0)          # [S_tot, Lt*O], O=1
        K_sel = K_all.index_select(0, seg_t)[:, :Lt]                         # [S, Lt]

        A = torch.zeros(S, Nx, Nx, dtype=dtype, device=device)              # lower-triangular
        A[:, tri[0], tri[1]] = K_sel
        Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2))        # [S, Nx, Nx]

        # normalisation via |det A| (exact because A is triangular)
        diagA   = A.diagonal(dim1=-2, dim2=-1)                              # [S, Nx]
        normal  = (self.invsqrt2pi ** Nx) * diagA.abs().prod(dim=-1)        # [S]

        # forward pieces (only the active segments contribute to f and its block-derivatives)
        xb   = x[:, None, :] - b_sel[None, :, :]                             # [B, S, Nx]
        Sxb  = torch.einsum('sij,bsj->bsi', Omega, xb)                       # [B, S, Nx]
        quad = (xb * Sxb).sum(dim=-1)                                        # [B, S]
        G    = normal[None, :] * torch.exp(-0.5 * quad)                      # [B, S]
        f    = torch.einsum('s,bs->b', alpha, G).unsqueeze(-1).contiguous()  # [B, 1]

        # A^{-T} via triangular solve (more stable than inverse)
        eye   = torch.eye(Nx, dtype=dtype, device=device).expand(S, Nx, Nx)  # [S, Nx, Nx]
        A_inv = torch.linalg.solve_triangular(A, eye, upper=False)           # [S, Nx, Nx], A A_inv = I
        A_inv_T = A_inv.transpose(-1, -2).contiguous()

        O = 1  # single-output PDF

        cache = {
            'SegmentedModel': True,
            'Nx': Nx, 'S': S, 'Pseg': Pseg, 'O': O,
            'Lt': Lt, 'tri': tri,
            'x': x.contiguous(),
            'y': y.contiguous(),
            'alpha': alpha,                # [S]
            'b': b_sel,                    # [S, Nx]
            'A': A.contiguous(),           # [S, Nx, Nx]
            'A_inv_T': A_inv_T,            # [S, Nx, Nx]
            'Omega': Omega.contiguous(),   # [S, Nx, Nx]
            'G': G.contiguous(),           # [B, S]
            'f': f,                        # [B, 1]
            'xb': xb.contiguous(),         # [B, S, Nx]
            'Sxb': Sxb.contiguous(),       # [B, S, Nx]
        }

        # Optional observational uncertainties -> target_sigma & sample_weights
        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=x.device, dtype=dtype)
            # normalize to [B, O]
            if sig.ndim == 0:      sig = sig.expand(B, O)
            elif sig.ndim == 1:    sig = sig.unsqueeze(-1).expand(B, O)
            elif sig.ndim >= 3:    sig = torch.sqrt((sig*sig).mean(dim=tuple(range(2, sig.ndim))))
            eps = torch.finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache['target_sigma']   = sig.contiguous()
            cache['sample_weights'] = (1.0 / (sig * sig)).contiguous()

        return cache

    def forward(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a_logits_all = torch.stack([ap.view(-1) for ap in a_pieces], dim=-1)  # [1,S]
        alpha = torch.softmax(a_logits_all, dim=-1).squeeze(0)                # [S]

        b_raw = torch.stack(b_pieces, dim=-1)
        b = b_raw[0] if b_raw.dim() == 3 else b_raw                           # [Nx,S]

        Nx, S = self.Nx_size, self.num_segments
        tri = torch.tril_indices(Nx, Nx, 0, device=self.device)
        K_stack = torch.stack(K_pieces, dim=-1)                                # [Lt,S]
        A = torch.zeros(Nx, Nx, S, dtype=self.dtype, device=self.device)
        A[tri[0], tri[1], :] = K_stack
        Omega = torch.einsum('ikw,jkw->ijw', A, A)                             # [Nx,Nx,S]

        # per-segment |det A| = ∏|diag(A)|  -> [S]
        diagA = A.diagonal(dim1=0, dim2=1).abs().prod(dim=-1)                  # [S]
        normalization = (self.invsqrt2pi ** Nx) * diagA                         # [S]

        xb  = x[..., :, None] - b[None, :, :]                                   # [B,Nx,S]
        Sxb = torch.einsum('nmw,bmw->bnw', Omega, xb)                           # [B,Nx,S]
        quad = torch.einsum('bnw,bnw->bw', xb, Sxb)                              # [B,S]
        act  = torch.exp(-0.5 * quad)                                           # [B,S]

        f = torch.einsum('s,bs->b', normalization * alpha, act)                 # [B]
        return f.unsqueeze(-1)

    # ------------------------------------------------------------------
    # Derivatives methods:
    # ------------------------------------------------------------------

    # First derivative wrt inputs: ∂f/∂x  [B,O,Nx]
    def grad(self, x):
        with torch.no_grad():
            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()
            # Global softmax over *segments* (same convention as build_cache)
            a_logits_all = torch.stack([ap.view(-1) for ap in a_pieces], dim=-1)  # --> [1, S] for O=1
            a = torch.softmax(a_logits_all, dim=-1).squeeze(0)                    # [S]
            # b can be [Nx,S] or [1,Nx,S]; take the [Nx,S] view
            b_raw = torch.stack(b_pieces, dim=-1)
            b = b_raw[0] if b_raw.dim() == 3 else b_raw                           # [Nx, S]

            tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=self.device)
            K_stack = torch.stack(K_pieces, dim=-1)                                            # [Nx*(Nx+1)/2, S]
            A = torch.zeros(self.Nx_size, self.Nx_size, self.num_segments,
                            dtype=self.dtype, device=self.device)
            A[tri[0], tri[1], :] = K_stack
            Omega = torch.einsum('ikw,jkw->ijw', A, A)                                         # [Nx, Nx, S]

            # diagA has shape (S, Nx); product over Nx gives per-segment |det(A)|
            diagA = A.diagonal(dim1=0, dim2=1)                                                 # [S, Nx]
            normalization = (self.invsqrt2pi ** self.Nx_size) * diagA.abs().prod(dim=-1)       # [S]

            xb = x[..., :, None] - b[None, :, :]                                               # [B, Nx, S]
            Sxb = torch.einsum('nmw,bmw->bnw', Omega, xb)                                      # [B, Nx, S]
            act = torch.exp(-0.5 * torch.einsum('bnw,bnw->bw', xb, Sxb))                       # [B, S]
            w = (normalization * a).unsqueeze(0) * act                                         # [B, S]

            g = -torch.einsum('bw,bnw->bn', w, Sxb)                                            # [B, Nx]
            return g.unsqueeze(1)                                                              # [B, 1, Nx]

    # Second derivative wrt inputs (input Hessian): ∂²f/∂x²  [B,O,Nx,Nx]
    def grad_grad(self, x):
        with torch.no_grad():
            # 1) parameters (expect Nout_size == 1)
            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()
            # Global softmax over *segments* (same convention as build_cache)
            a_logits_all = torch.stack([ap.view(-1) for ap in a_pieces], dim=-1)  # --> [1, S] for O=1
            a = torch.softmax(a_logits_all, dim=-1).squeeze(0)                    # [S]
            # b can be [Nx,S] or [1,Nx,S]; take the [Nx,S] view
            b_raw = torch.stack(b_pieces, dim=-1)
            b = b_raw[0] if b_raw.dim() == 3 else b_raw                           # [Nx, S]

            # 2) build A (lower-tri factors) and Ω = A Aᵀ for all segments at once
            tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=self.device)
            K_stack = torch.stack(K_pieces, dim=-1)               # [Nx*(Nx+1)/2, S]
            A = torch.zeros(self.Nx_size, self.Nx_size, self.num_segments,
                            dtype=self.dtype, device=self.device) # [Nx, Nx, S]
            A[tri[0], tri[1], :] = K_stack
            Omega = torch.einsum('ikw,jkw->ijw', A, A)            # [Nx, Nx, S]

            # 3) normalisation sqrt(det(Ω)) = |det(A)| = ∏ |diag(A)|
            # diagA has shape (S, Nx); product over Nx gives per-segment |det(A)|
            diagA = A.diagonal(dim1=0, dim2=1)                                                 # [S, Nx]
            normalization = (self.invsqrt2pi ** self.Nx_size) * diagA.abs().prod(dim=-1)       # [S]

            # 4) common intermediates per batch
            xb   = x[..., :, None] - b[None, :, :]                # [B, Nx, S]
            Sxb  = torch.einsum('nmw,bmw->bnw', Omega, xb)        # [B, Nx, S]
            xbSxb = torch.einsum('bnw,bnw->bw', xb, Sxb)          # [B, S]
            act  = torch.exp(-0.5 * xbSxb)                        # [B, S]
            w    = (normalization * a).unsqueeze(0) * act         # [B, S]   (α_k(x) per batch)

            # 5) Hessian: ∑_k α_k [ Sxb_k Sxb_kᵀ - Ω_k ]
            H_rank1 = torch.einsum('bk,bnk,bmk->bnm', w, Sxb, Sxb)    # [B, Nx, Nx]
            H_iso   = torch.einsum('nmw,bw->bnm', Omega, w)           # [B, Nx, Nx]
            H = H_rank1 - H_iso                                       # [B, Nx, Nx]

            # optional: symmetrize to kill tiny numerical asymmetries
            H = 0.5 * (H + H.transpose(-1, -2))

            return H.unsqueeze(1)  # [B, 1, Nx, Nx]

    # ------------------------------------------------------------------
    # Parameter Jacobians (selected segments):
    # ------------------------------------------------------------------

    # Param-Jacobian J_{f,θ} for chosen segments (f‑semantics), packed OSTP  [B,O,S*Pseg]
    def analytic_jacobian(self, x, segments=None):
        with torch.no_grad():
            B, Nx = x.shape[0], self.Nx_size
            if segments is None:
                segments = torch.arange(self.num_segments, device=self.device, dtype=torch.long)
            seg_t = torch.as_tensor(segments, device=self.device, dtype=torch.long)

            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()
            a_logits_all = torch.stack([ap.view(-1) for ap in a_pieces], dim=-1)       # [1,S_tot]
            alpha_all = torch.softmax(a_logits_all, dim=-1).squeeze(0)                 # [S_tot]
            alpha = alpha_all.index_select(0, seg_t)                                    # [S]

            (Nx*(Nx+1))//2
            tri = torch.tril_indices(Nx, Nx, 0, device=self.device)

            K_all = torch.stack([kp.view(-1) for kp in K_pieces], dim=0)                # [S_tot,Lt]
            K_sel = K_all.index_select(0, seg_t)                                        # [S,Lt]
            A = torch.zeros(len(seg_t), Nx, Nx, dtype=self.dtype, device=self.device)
            A[:, tri[0], tri[1]] = K_sel
            AT = A.transpose(-1, -2)
            Omega = torch.einsum('sik,skj->sij', A, AT)                                 # [S,Nx,Nx]
            diagA = A.diagonal(dim1=-2, dim2=-1).abs().prod(dim=-1)                     # [S]
            normal = (self.invsqrt2pi ** Nx) * diagA                                    # [S]

            b_all = torch.stack([bp.view(-1) for bp in b_pieces], dim=0)                # [S_tot,Nx]
            b_sel = b_all.index_select(0, seg_t)                                        # [S,Nx]

            xb  = x[:, None, :] - b_sel[None, :, :]                                     # [B,S,Nx]
            Sxb = torch.einsum('sij,bsj->bsi', Omega, xb)                               # [B,S,Nx]
            quad = (xb*Sxb).sum(-1)                                                     # [B,S]
            G_part = normal[None, :]*torch.exp(-0.5*quad)                               # [B,S]
            sum_f = torch.einsum('s,bs->b', alpha, G_part)                              # [B]

            da = alpha*(G_part - sum_f[:, None])                                        # [B,S]
            db = (alpha[None, :]*G_part).unsqueeze(-1)*Sxb                              # [B,S,Nx]

            I = torch.eye(Nx, dtype=self.dtype, device=self.device).expand_as(A)
            A_inv = torch.linalg.solve_triangular(A, I, upper=False)
            A_inv_T = A_inv.transpose(-1, -2).contiguous()
            outer = xb.unsqueeze(-1)*xb.unsqueeze(-2)                                   # [B,S,Nx,Nx]
            T = A_inv_T.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)         # [B,S,Nx,Nx]
            dK = (alpha[None, :]*G_part).view(B, -1, 1, 1)*T
            dK = dK[:, :, tri[0], tri[1]]                                               # [B,S,Lt]

            dG_da = da.unsqueeze(1).unsqueeze(1)                                        # [B,1,1,S]
            dG_db = db.permute(0, 2, 1).unsqueeze(1)                                    # [B,1,Nx,S]
            dG_dK = dK.permute(0, 2, 1).unsqueeze(1)                                    # [B,1,Lt,S]

            dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)                          # [B,1,1+Nx+Lt,S]
            J = dG_block.permute(0, 1, 3, 2).contiguous().view(B, self.Nout_size, -1)   # [B,1,S*(1+Nx+Lt)]
            return J

    # Param-Jacobian J_{f,θ} from cache (f‑semantics), packed OSTP  [B,O,P] or [B,P]
    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian in **OSTP** column order.

        Parameters
        ----------
        cache : dict        # produced by build_cache
        out_dim : int | None
            * None  -> shape (B,  1, P)  with all outputs (P_Model currently O=1)
            *  int  -> shape (B,     P)  for the selected output

        Notes
        -----
        Packing per segment (Pseg = 1 + Nx + Lt):
            [ a , b[0:Nx] , K_lower[0:Lt] ]
        """
        # ------------- unpack shapes / tensors already in the cache -------------
        Nx   = cache['Nx']                    # input dimension
        S    = cache['S']                     # active segments
        Lt   = cache['Lt']                    # #lower-tri entries per segment
        tri  = cache['tri']                   # lower-triangular indices

        # forward pieces / cached intermediates
        alpha = cache['alpha']                # (S,)
        G     = cache['G']                    # (B,S)
        f     = cache['f']                    # (B,1)
        xb    = cache['xb']                   # (B,S,Nx)
        Sxb   = cache['Sxb']                  # (B,S,Nx)
        A      = cache['A']                   # (S,Nx,Nx)
        A_invT = cache['A_inv_T']             # (S,Nx,Nx)

        B = G.size(0)
        O = 1                                 # single-output pdf
        Pseg = 1 + Nx + Lt
        Ptot = S * Pseg

        # ----------------------------------------------------------------------
        # 1. partials w.r.t. a, b, K  (we’ll build them in (B,O,*,S) layout)
        # ----------------------------------------------------------------------
        # d f / d a_k  = α_k (G_k - f)
        delta = G - f                          # (B,S)
        dG_da = (alpha * delta)                # (B,S)

        # d f / d b_k  = α_k G_k · Ω_k (x - b_k)  [use Sxb = Ω(x-b)]
        factor = (alpha.unsqueeze(0) * G)      # (B,S)
        dG_db  = factor.unsqueeze(-1) * Sxb    # (B,S,Nx)

        # d f / d A_k  = α_k G_k · [A^{-T} - (x-b)(x-b)^T A]
        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                # (B,S,Nx,Nx)
        T     = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
        dG_dK = (factor.view(B, S, 1, 1) * T)[:, :, tri[0], tri[1]]  # (B,S,Lt)

        # reshape to OSTP-friendly blocks: (B,O, param_block, S)
        dG_da = dG_da.unsqueeze(1).unsqueeze(1)                   # (B,1,   1,S)
        dG_db = dG_db.permute(0,2,1).unsqueeze(1)                 # (B,1,  Nx,S)
        dG_dK = dG_dK.permute(0,2,1).unsqueeze(1)                 # (B,1,  Lt,S)

        # ----------------------------------------------------------------------
        # 2. concatenate parameter blocks, permute to (B,O,S,Pseg), flatten
        # ----------------------------------------------------------------------
        dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)        # (B,1,Pseg,S)
        dG_block = dG_block.permute(0, 1, 3, 2).contiguous()      # (B,1,S,Pseg)
        J_full   = dG_block.view(B, O, Ptot)                      # (B,1,P)

        # ----------------------------------------------------------------------
        # 3. select a single output if requested (P_Model: O == 1)
        # ----------------------------------------------------------------------
        if out_dim is not None:
            return J_full[:, 0]                                   # (B,P)
        return J_full                                             # (B,1,P)

    def analytic_normal_equations_from_cache(self, cache, rhs, out_dim=None):
        """
        Fused ``J^T rhs``, ``J^T W J`` and diagonal for the cached forward map.

        ``P_Model`` is a single-output density model, but this mirrors the
        ``G_Model`` helper so direct cached solvers and adaptors can use the
        same API.  The returned parameter order is OSTP, per segment
        ``[a_logit | b[0:Nx] | K_lower[0:Lt]]``.
        """
        with torch.no_grad():
            J = self.analytic_jacobian_from_cache(cache, out_dim=None)       # [B,1,P]
            B = J.size(0)
            rhs_flat = torch.as_tensor(rhs, device=J.device, dtype=J.dtype).reshape(B, -1)
            rhs_flat = rhs_flat[:, :1]

            JTrhs = torch.einsum('bo,boi->oi', rhs_flat, J)

            sw = cache.get('sample_weights')
            if sw is None:
                H = torch.einsum('boi,boj->oij', J, J)
            else:
                w = torch.as_tensor(sw, device=J.device, dtype=J.dtype)
                if w.ndim == 1:
                    w = w[:, None]
                else:
                    w = w.reshape(B, -1)[:, :1]
                H = torch.einsum('bo,boi,boj->oij', w, J, J)

            diag = torch.diagonal(H, dim1=-2, dim2=-1).contiguous()
            return JTrhs.to(self.dtype), H.to(self.dtype), diag.to(self.dtype)

    # ∂/∂x of param-Jacobian: J_{∂f/∂x,θ} for chosen segments  [B,O,Nx,S*Pseg]
    def grad_analytic_jacobian(self, x, segments):
        """
        Jacobian of the *gradient map*  ∂f/∂x  w.r.t. parameters θ = [a, b, K_lower],
        built analytically for the Hermitian (triangular-factor) P_Model.

        Notes
        -----
        * Accepts exactly one batch dimension: x shape [B, Nx].
        * Output is shaped like the G_Model analogue: [B, 1, Nx, S*Pseg],
        where Pseg = 1 + Nx + Lt and Lt = Nx*(Nx+1)/2 (lower-tri entries of A).
        * Packing per segment is [a | b (Nx) | K_lower (Lt)].
        """
        with torch.no_grad():
            device, dtype = x.device, x.dtype
            B, Nx = x.shape
            nlen  = B

            # ---- segments / indexing ------------------------------------------------
            seg_t = torch.as_tensor(segments, device=device, dtype=torch.long)
            S     = seg_t.numel()
            Lt    = (Nx * (Nx + 1)) // 2
            Pseg  = 1 + Nx + Lt
            tri   = torch.tril_indices(Nx, Nx, 0, device=device)

            # ---- parameters (gather, then select 'segments'); softmax is *global* ----
            a_list, b_list, c_list, K_list = self.get_parameters()  # (c_list unused here)

            # a-logits over all segments, then softmax; select active α
            a_logits_all = torch.stack([ap.view(-1) for ap in a_list], dim=-1)      # [1, S_tot]
            alpha_all    = torch.softmax(a_logits_all, dim=-1)                      # [1, S_tot]
            alpha        = alpha_all[0].index_select(0, seg_t).to(device=device, dtype=dtype)  # [S]

            # b per segment → [S, Nx]
            b_all = torch.stack([bp.view(-1) for bp in b_list], dim=0)              # [S_tot, Nx]
            b     = b_all.index_select(0, seg_t).to(device=device, dtype=dtype)     # [S, Nx]

            # K: lower-tri A entries per segment → build A, then Ω = A Aᵀ
            K_all = torch.stack([kp.view(-1) for kp in K_list], dim=0)              # [S_tot, Lt]
            K_sel = K_all.index_select(0, seg_t)[:, :Lt].to(device=device, dtype=dtype)  # [S, Lt]

            A = torch.zeros(S, Nx, Nx, device=device, dtype=dtype)                  # [S,Nx,Nx]
            A[:, tri[0], tri[1]] = K_sel
            At = A.transpose(-1, -2)
            Omega = torch.einsum('sik,skj->sij', A, At)                             # [S,Nx,Nx]

            # normalization via |det A| = ∏|diag(A)| (exact for triangular)
            diagA = A.diagonal(dim1=-2, dim2=-1)                                    # [S,Nx]
            normal = (self.invsqrt2pi ** Nx) * diagA.abs().prod(dim=-1)             # [S]

            # ---- forward pieces on the active subset --------------------------------
            xb   = x[:, None, :] - b[None, :, :]                                    # [B,S,Nx]
            Sxb  = torch.einsum('sij,bsj->bsi', Omega, xb)                          # [B,S,Nx]  (v_k)
            quad = (xb * Sxb).sum(dim=-1)                                           # [B,S]
            G    = normal[None, :] * torch.exp(-0.5 * quad)                         # [B,S]
            factor = alpha.unsqueeze(0) * G                                          # [B,S]     (α_k G_k)

            # full gradient (for the 'a' block):  g = ∂f/∂x = -Σ_k α_k G_k v_k
            g = -torch.einsum('bs,bsn->bn', factor, Sxb)                             # [B,Nx]

            # ======================================================================
            # d(∂f/∂x)/d(a)  block  → [B, 1, Nx_grad, 1_param, S]
            #   ∂g/∂a_k = -α_k [ G_k v_k + g ]
            # ======================================================================
            term1_a = factor.unsqueeze(-1) * Sxb                                     # [B,S,Nx]
            term2_a = alpha.view(1, S, 1) * g.view(B, 1, Nx)                         # [B,S,Nx]
            dGrad_da = -(term1_a + term2_a)                                          # [B,S,Nx]
            dGrad_da = dGrad_da.permute(0, 2, 1).unsqueeze(1).unsqueeze(3)           # [B,1,Nx,1,S]

            # ======================================================================
            # d(∂f/∂x)/d(b)  block  → [B, 1, Nx_grad, Nx_param, S]
            #   For component k: ∂(G_k v_k)/∂b_k = G_k [ v_k v_kᵀ - Ω_k ]
            #   ⇒ ∂g/∂b_k = -α_k G_k [ v_k v_kᵀ - Ω_k ]
            # ======================================================================
            rank1 = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)                          # [B,S,Nx,Nx]
            diff  = rank1 - Omega.unsqueeze(0)                                       # [B,S,Nx,Nx]
            dGrad_db = -factor.view(B, S, 1, 1) * diff                               # [B,S,Nx,Nx]
            dGrad_db = dGrad_db.permute(0, 2, 3, 1).unsqueeze(1)                     # [B,1,Nx,Nx,S]

            # ======================================================================
            # d(∂f/∂x)/d(K_lower)  block  → [B, 1, Nx_grad, Lt_param, S]
            # Parameterization: K_lower are the entries of A (lower-tri).
            # For component k:
            #   ∂G_k/∂A = G_k [ A^{-T} - (x-b)(x-b)ᵀ A ]  := G_k T_k
            #   v_k = Ω_k (x-b) = A Aᵀ (x-b),  y_k = Aᵀ (x-b)
            #   ∂v_m/∂A_{iℓ} = δ_{m,i} y_ℓ + A_{mℓ} (x-b)_i
            # ⇒ ∂(G v_m)/∂A_{iℓ} = G [ T_{iℓ} v_m + δ_{m,i} y_ℓ + A_{mℓ} (x-b)_i ]
            # ⇒ ∂g_m/∂A_{iℓ}    = -α G [ T_{iℓ} v_m + δ_{m,i} y_ℓ + A_{mℓ} (x-b)_i ].
            # ======================================================================
            # A^{-T} via triangular solve (stable)
            eye   = torch.eye(Nx, device=device, dtype=dtype).expand(S, Nx, Nx)
            A_inv = torch.linalg.solve_triangular(A, eye, upper=False)               # [S,Nx,Nx]
            A_invT= A_inv.transpose(-1, -2).contiguous()                             # [S,Nx,Nx]

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                              # [B,S,Nx,Nx]
            T = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)       # [B,S,Nx,Nx]

            y = torch.einsum('sji,bsj->bsi', A, xb)                                  # [B,S,Nx]  (Aᵀ (x-b))

            term1_K = T.unsqueeze(2) * Sxb.unsqueeze(-1).unsqueeze(-1)               # [B,S,Nx_m,Nx_i,Nx_l]
            I = torch.eye(Nx, device=device, dtype=dtype).view(1,1,Nx,Nx,1)          # δ_{m,i}
            term2_K = I * y.unsqueeze(2).unsqueeze(3)                                 # [B,S,Nx_m,Nx_i,Nx_l]
            term3_K = A.unsqueeze(0).unsqueeze(3) * xb.unsqueeze(2).unsqueeze(4)      # [B,S,Nx_m,Nx_i,Nx_l]

            dGrad_dK_6D = -factor.view(B, S, 1, 1, 1) * (term1_K + term2_K + term3_K) # [B,S,Nx_m,Nx_i,Nx_l]
            dGrad_dK = dGrad_dK_6D[:, :, :, tri[0], tri[1]]                           # [B,S,Nx,Lt]
            dGrad_dK = dGrad_dK.permute(0, 2, 3, 1).unsqueeze(1)                      # [B,1,Nx,Lt,S]

            # ---- concatenate per segment, then flatten to [B, 1, Nx, S*Pseg] ----
            dGrad_block = torch.cat([dGrad_da, dGrad_db, dGrad_dK], dim=3)            # [B,1,Nx,Pseg,S]
            dGrad_block = dGrad_block.permute(0, 1, 2, 4, 3).contiguous()             # [B,1,Nx,S,Pseg]
            dGrad_block = dGrad_block.view(nlen, 1, Nx, S * Pseg)

            return dGrad_block

    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Jacobian of the input-gradient map with respect to parameters.

        Returns ``[B,1,Nx,P]`` for ``out_dim is None`` and ``[B,Nx,P]`` for a
        selected output, with OSTP packing per segment
        ``[a_logit | b[0:Nx] | K_lower[0:Lt]]``.
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']
            G     = cache['G']
            xb    = cache['xb']
            Sxb   = cache['Sxb']
            A     = cache['A']
            AinvT = cache['A_inv_T']
            Omega = cache['Omega']

            B     = G.size(0)
            Pseg  = 1 + Nx + Lt
            factor = alpha.unsqueeze(0) * G

            grad_f = -torch.einsum('bs,bsn->bn', factor, Sxb)

            # a-logit block: alpha_s (grad G_s - grad f)
            grad_G = -G.unsqueeze(-1) * Sxb
            J_a = alpha.view(1, S, 1) * (grad_G - grad_f[:, None, :])
            J_a = J_a.permute(0, 2, 1).contiguous().unsqueeze(-1)      # [B,Nx,S,1]

            # b block: alpha_s G_s (Omega_s - u_s u_s^T), u_s = Omega_s(x-b_s)
            uu = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)
            J_b = factor.view(B, S, 1, 1) * (Omega.unsqueeze(0) - uu)
            J_b = J_b.permute(0, 2, 1, 3).contiguous()                 # [B,Nx,S,Nx]

            # A/lower-tri block.
            u      = torch.einsum('sji,bsj->bsi', A, xb)               # A^T(x-b)
            termA  = Sxb.unsqueeze(3).unsqueeze(4) * AinvT.unsqueeze(0).unsqueeze(2)
            termB  = xb.unsqueeze(2).unsqueeze(4) * u.unsqueeze(2).unsqueeze(3) * Sxb.unsqueeze(3).unsqueeze(4)
            termC  = xb.unsqueeze(2).unsqueeze(4) * A.unsqueeze(0).unsqueeze(3)
            eyeMI  = torch.eye(Nx, dtype=G.dtype, device=G.device).view(1, 1, Nx, Nx, 1)
            termD  = eyeMI * u.unsqueeze(2).unsqueeze(3)
            J_K_5d = -factor.view(B, S, 1, 1, 1) * (termA - termB + termC + termD)
            J_K = J_K_5d[:, :, :, tri[0], tri[1]].permute(0, 2, 1, 3).contiguous()

            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)                 # [B,Nx,S,Pseg]
            J = J_seg.view(B, Nx, S * Pseg).unsqueeze(1).to(self.dtype)
            return J[:, 0] if out_dim is not None else J

    # ------------------------------------------------------------------
    # First‑order JVP/VJP in parameter space (f‑semantics):
    # ------------------------------------------------------------------

    # Param JVP: (J_{f,θ} · v)  [B,O] or [B]
    def _pdf_jacobian_blocks_from_cache(self, cache):
        """
        Direction-independent Jacobian blocks, memoized in the cache dict.

        Returns (da, db, dK) with shapes (B,S), (B,S,Nx), (B,S,Lt) — exactly
        the partials the scalar JVP/VJP used to recompute on every call.  A
        cache encodes one linearization point (the invariant jvp/vjp already
        rely on), so the blocks are computed once and shared by every product
        against that cache: scalar, batched, and normal products all become
        plain contractions.  Memory: B·S·Pseg values (the packed Jacobian).
        """
        blocks = cache.get("_pdf_jac_blocks", None)
        if blocks is not None:
            return blocks

        alpha   = cache["alpha"]           # (S,)
        G       = cache["G"]               # (B,S)
        f       = cache["f"]               # (B,1)
        xb      = cache["xb"]              # (B,S,Nx)
        Sxb     = cache["Sxb"]             # (B,S,Nx)
        A       = cache["A"]               # (S,Nx,Nx)
        A_inv_T = cache["A_inv_T"]         # (S,Nx,Nx)
        tri     = cache["tri"]
        B, S = G.shape

        da = alpha * (G - f)                                 # (B,S)

        factor = alpha.unsqueeze(0) * G                      # (B,S)
        db = factor.unsqueeze(-1) * Sxb                      # (B,S,Nx)

        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)          # (B,S,Nx,Nx)
        T = A_inv_T.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
        dK = factor.view(B, S, 1, 1) * T                     # (B,S,Nx,Nx)
        dK = dK[:, :, tri[0], tri[1]].contiguous()           # (B,S,Lt)

        blocks = (da, db, dK)
        cache["_pdf_jac_blocks"] = blocks
        return blocks

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product       J · v        (forward-mode)

        Parameters
        ----------
        cache : dict        - produced by build_cache()
        v     : 1-D or 2-D  - (S*Pseg,)  or  (1, S*Pseg)
                            S = active segments
                            Pseg = 1 + Nx + Lt  (Lt = #independent K entries)

        Returns
        -------
        Tensor of shape (B, 1)   - one scalar per data point
        """
        Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]

        # ------------------- parse the parameter-space vector -------------------
        v_flat = v.to(cache["G"]).reshape(-1)              # (S*Pseg,)
        Pseg   = 1 + Nx + Lt
        assert v_flat.numel() == S * Pseg, "incompatible v length"

        v_seg  = v_flat.view(S, Pseg)                      # (S,Pseg)
        v_a    = v_seg[:, 0]                               # (S,)
        v_b    = v_seg[:, 1 : 1+Nx]                        # (S,Nx)
        v_K    = v_seg[:, 1+Nx : ]                         # (S,Lt)

        # ------------------- contract with the memoized blocks ------------------
        da, db, dK = self._pdf_jacobian_blocks_from_cache(cache)
        term_a = torch.matmul(da, v_a)                     # (B,)
        term_b = torch.einsum('bsd,sd->b', db, v_b)        # (B,)
        term_K = torch.einsum('bsd,sd->b', dK, v_K)        # (B,)

        jvp = term_a + term_b + term_K                    # (B,)

        # Contract shared with G_Model: out_dim selected -> (B,); full -> (B,O).
        # Composite adaptors (DualSegmentedAdaptor) sum per-output JVPs and rely
        # on the (B,) form to avoid broadcasting across the batch axis.
        if out_dim is not None:
            return jvp                                    # (B,)
        return jvp.unsqueeze(1)                           # (B,1)  - matches Nout_size

    # Param VJP: (J_{f,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product  Jᵀ · v   using the cached quantities.
        Returns a tensor with shape  (1 ,  S * (1+Nx+Lt) ).
        """
        G = cache["G"]
        B = G.size(0)
        v = v.reshape(B, 1).to(G)          # (B,1)

        da, db, dK = self._pdf_jacobian_blocks_from_cache(cache)

        # contract with v, then pack per segment as [a | b(Nx) | K(Lt)]
        v_da = (v * da).sum(0)                               # (S,)
        v_db = (v.unsqueeze(-1) * db).sum(0)                 # (S,Nx)
        v_dK = (v.unsqueeze(-1) * dK).sum(0)                 # (S,Lt)

        JTv = torch.cat([v_da.unsqueeze(1), v_db, v_dK], dim=1)  # (S,Pseg)
        return JTv.reshape(1, -1)

    # ------------------------------------------------------------------
    #  Batched products (same contracts as G_Model's kernels): these are
    #  what let the matrix-free routes (PCG matvecs, Nystrom sketch columns)
    #  run as single contractions against the memoized Jacobian blocks
    #  instead of one scalar JVP/VJP python call per column.
    # ------------------------------------------------------------------
    def analytic_jvp_multi_from_cache(self, cache, V, out_dim=None):
        """Batched JVP ``J V`` for R directions: V (R, S*Pseg) -> (B, R)."""
        Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
        Pseg = 1 + Nx + Lt
        da, db, dK = self._pdf_jacobian_blocks_from_cache(cache)
        Vt = V.to(da).reshape(-1, S, Pseg)                 # (R,S,Pseg)
        v_a = Vt[..., 0]                                   # (R,S)
        v_b = Vt[..., 1:1+Nx]                              # (R,S,Nx)
        v_K = Vt[..., 1+Nx:]                               # (R,S,Lt)
        out = da @ v_a.t()                                 # (B,R)
        out = out + torch.einsum('bsn,rsn->br', db, v_b)
        out = out + torch.einsum('bsl,rsl->br', dK, v_K)
        return out

    def analytic_vjp_multi_from_cache(self, cache, V, out_dim=None):
        """Batched VJP ``Jᵀ V`` for R vectors: V (B, R) -> (R, S*Pseg)."""
        da, db, dK = self._pdf_jacobian_blocks_from_cache(cache)
        B = da.shape[0]
        Wm = V.reshape(B, -1).to(da)                       # (B,R)
        ga = Wm.t() @ da                                   # (R,S)
        gb = torch.einsum('br,bsn->rsn', Wm, db)           # (R,S,Nx)
        gK = torch.einsum('br,bsl->rsl', Wm, dK)           # (R,S,Lt)
        R = Wm.shape[1]
        return torch.cat([ga.unsqueeze(-1), gb, gK], dim=-1).reshape(R, -1)

    def _normal_row_weight(self, cache, out_dim, row_weight=None, row_weight_scalar=None):
        B = int(cache['x'].shape[0])
        if row_weight is not None:
            w = torch.as_tensor(row_weight, device=cache['x'].device, dtype=cache['x'].dtype)
            if w.ndim == 1:
                if int(w.numel()) != B:
                    raise NotImplementedError("row_weight length does not match batch size")
                return w.reshape(B)
            w = w.reshape(B, -1)
            if out_dim is not None:
                return w[:, int(out_dim)]
            if int(w.shape[1]) == 1:
                return w[:, 0]
            raise NotImplementedError("normal_matvec requires out_dim for multi-output row weights")
        if row_weight_scalar is not None:
            return float(row_weight_scalar)
        return None

    def normal_matmat_from_cache(self, cache, V, out_dim=None, row_weight=None, row_weight_scalar=None):
        """Direct block product ``J_f^T W J_f V``: V (P, R) -> (P, R)."""
        if V.dim() == 1:
            return self.normal_matmat_from_cache(
                cache, V.reshape(-1, 1), out_dim=out_dim,
                row_weight=row_weight, row_weight_scalar=row_weight_scalar,
            ).reshape(-1, 1)
        JV = self.analytic_jvp_multi_from_cache(cache, V.t().contiguous(), out_dim=out_dim)  # (B,R)
        w = self._normal_row_weight(cache, out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        if torch.is_tensor(w):
            JV = w.reshape(-1, 1) * JV
        elif w is not None:
            JV = float(w) * JV
        JTWJV = self.analytic_vjp_multi_from_cache(cache, JV, out_dim=out_dim)               # (R,P)
        return JTWJV.t().contiguous()

    def normal_matvec_from_cache(self, cache, v, out_dim=None, row_weight=None, row_weight_scalar=None):
        """Direct ``J_f^T W J_f v`` for a single direction (returns (P,))."""
        return self.normal_matmat_from_cache(
            cache, v.reshape(-1, 1), out_dim=out_dim,
            row_weight=row_weight, row_weight_scalar=row_weight_scalar,
        ).reshape(-1)

    # ------------------------------------------------------------------
    # Gauss-Newton/LM in parameter space for f:
    # ------------------------------------------------------------------

    # Gauss–Newton/LM Hessian in θ for f: J_{f,θ}ᵀ J_{f,θ}  [O,P,P] or [1,P,P]
    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Exact Hessian   H = ∑_{b=1}^{B}  g_b  g_bᵀ    with

            g_b = ∂f_b / ∂θ              (θ = concatenated parameter vector)

        where f_b is the single output of P_Model for data point b.

        Returns
        -------
        Tensor of shape (n_params , n_params)  —  symmetric and positive-semi-definite.
        """
        with torch.no_grad():
            # ------------------------------------------------------------------ #
            #                    unpack cached quantities                         #
            # ------------------------------------------------------------------ #
            Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
            tri       = cache["tri"]

            alpha = cache["alpha"]             # (S,)
            G     = cache["G"]                 # (B,S)
            f     = cache["f"]                 # (B,1)
            xb    = cache["xb"]                # (B,S,Nx)
            Sxb   = cache["Sxb"]               # (B,S,Nx)

            A      = cache["A"]                # (S,Nx,Nx)
            A_invT = cache["A_inv_T"]          # (S,Nx,Nx)

            B = G.size(0)

            # ------------------------------------------------------------------ #
            #                   first-order blocks  g_b                           #
            # ------------------------------------------------------------------ #
            delta  = G - f                                     # (B,S)

            # a-block
            g_a = alpha * delta                                # (B,S)

            # b-block
            factor = alpha.unsqueeze(0) * G                    # (B,S)
            g_b = factor.unsqueeze(-1) * Sxb                   # (B,S,Nx)

            # K-block
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)        # (B,S,Nx,Nx)
            T     = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
            g_K   = factor.view(B, S, 1, 1) * T                # (B,S,Nx,Nx)
            g_K   = g_K[:, :, tri[0], tri[1]]                  # (B,S,Lt)

            # ------------------------------------------------------------------ #
            #             flatten g_b -> (B , n_params)  in the usual order        #
            # ------------------------------------------------------------------ #

            # Concatenate all tensors along the last dimension for each segment
            Gmat = torch.cat([g_a.unsqueeze(-1), g_b, g_K], dim=2)  # (B,S,1+Nx+Lt)
            Gmat = Gmat.reshape(B, S * (1+Nx+Lt))  # (B, n_params)

            # ------------------------------------------------------------------ #
            #              Hessian  H = Gmatᵀ · Gmat   (B sum)                    #
            # ------------------------------------------------------------------ #
            # H = Gmat.T @ Gmat                     # (n_params , n_params)

            sample_weights = cache.get('sample_weights')
            if sample_weights is None:                                # w -> [B, O] or [B]
                H = torch.einsum('bi,bj->ij', Gmat, Gmat)             # [Np, Np]
            else:                                                     # w -> [B, O]
                # sample_weights can only be [B, 1] or [B], so this next line should work
                sample_weights = sample_weights.flatten()
                H = torch.einsum('b,bi,bj->ij', sample_weights, Gmat, Gmat)

            return H.unsqueeze(0).to(self.dtype).contiguous()         # (1,P,P)

    # Exact diagonal of Gauss–Newton/LM Hessian in θ for f  [O,P] or [1,P]
    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian for the single-output P_Model,
        re-using tensors prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain:
                'alpha' [S], 'G' [B,S], 'f' [B,1], 'xb' [B,S,Nx], 'Sxb' [B,S,Nx],
                'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'tri' (lower-tri indices) and
            (optionally) 'sample_weights'.
        out_dim : int | None
            Present for API symmetry; ignored here (P_Model currently has O=1).

        Returns
        -------
        torch.Tensor
            Diagonal of the GN Hessian with shape  (1, S*Pseg), dtype identical to the
            network parameters.  Here  Pseg = 1 + Nx + Lt  with  Lt = Nx·(Nx+1)/2.
            Packing per segment: [a, b (Nx), K_lower (Lt)].
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']             # [S]
            G     = cache['G']                 # [B,S]
            f     = cache['f']                 # [B,1]
            xb    = cache['xb']                # [B,S,Nx]
            Sxb   = cache['Sxb']               # [B,S,Nx]
            A      = cache['A']                # [S,Nx,Nx]
            A_invT = cache['A_inv_T']          # [S,Nx,Nx]

            B     = G.size(0)
            Pseg  = 1 + Nx + Lt

            # ------------------------------------------------------------------
            # Map sample weights to per-sample (w_b) and per-sample-feature (w_bN)
            # Accepted shapes (examples): [B], [B,1], [B,Nx], [B,1,Nx].
            # Everything else falls back to a reasonable broadcast.
            # ------------------------------------------------------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_b  = G.new_ones(B)                          # [B]
                w_bN = G.new_ones(B, Nx)                      # [B,Nx]
            else:
                w_raw = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if w_raw.ndim == 1:                           # [B]
                    w_b  = w_raw
                    w_bN = w_raw[:, None].expand(B, Nx)
                elif w_raw.ndim == 2:
                    if w_raw.size(1) == 1:                    # [B,1]
                        w_b  = w_raw[:, 0]
                        w_bN = w_b[:, None].expand(B, Nx)
                    elif w_raw.size(1) == Nx:                 # [B,Nx]
                        w_bN = w_raw
                        w_b  = w_raw.mean(dim=1)
                    else:                                     # treat as [B,O] with O=1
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

            # ------------------------------------------------------------------
            # Per-parameter Jacobian squares (block-wise)
            #   ∂f/∂a_k = α_k (G_k - f)
            #   ∂f/∂b_k = α_k G_k · Ω_k (x - b_k)  → uses Sxb
            #   ∂f/∂A_k = α_k G_k · [A_k^{-T} - (x-b_k)(x-b_k)^T A_k]
            # ------------------------------------------------------------------
            delta  = G - f                                      # [B,S]

            g_a_sq = (alpha * delta).pow(2)                     # [B,S]

            factor = alpha.unsqueeze(0) * G                     # [B,S]
            g_b_sq = (factor.unsqueeze(-1) * Sxb).pow(2)        # [B,S,Nx]

            outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)        # [B,S,Nx,Nx]
            T      = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
            g_K_sq = (factor.view(B, S, 1, 1) * T).pow(2)       # [B,S,Nx,Nx]
            g_K_sq = g_K_sq[:, :, tri[0], tri[1]]               # [B,S,Lt]

            # ------------------------------------------------------------------
            # Weighted sums over the batch → diagonal entries per parameter
            # ------------------------------------------------------------------
            diag_a = torch.einsum('b,bs->s',      w_b,  g_a_sq)   # [S]
            diag_b = torch.einsum('bn,bsn->sn',   w_bN, g_b_sq)   # [S,Nx]
            diag_K = torch.einsum('b,bsl->sl',    w_b,  g_K_sq)   # [S,Lt]

            # ------------------------------------------------------------------
            # Pack per segment: [a | b(Nx) | K_lower(Lt)] → (1, S*Pseg)
            # ------------------------------------------------------------------
            diag = torch.cat([diag_a[:, None], diag_b, diag_K], dim=1)  # [S, Pseg]
            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Gradient model (∂f/∂x) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for gradient model: (J_{∂f/∂x,θ} · v)  [B,O,Nx] or [B,Nx]
    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the *input gradient*:
            (J_{∇_x f} @ v)(x) = d/dε|_{0} ∇_x f(x; θ + ε v)

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain:
                'alpha' [S], 'G' [B,S], 'f' [B,1], 'xb' [B,S,Nx], 'Sxb' [B,S,Nx],
                'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'Omega' [S,Nx,Nx], 'tri', 'Nx','S','Lt'.
        v : torch.Tensor
            Tangent in parameter space, flattened per segment in the order:
                [a, b (Nx), K_lower (Lt)].
            Shape: (S*(1+Nx+Lt),) or (1, S*(1+Nx+Lt)).
        out_dim : int | None
            Present for API symmetry with G_Model. Ignored (P_Model has O=1).
            Return shape is [B, Nx] if out_dim is int, else [B, 1, Nx].

        Returns
        -------
        torch.Tensor
            J_grad @ v with shape [B, Nx] (single output) or [B, 1, Nx] if out_dim is None.
        """
        with torch.no_grad():
            Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
            tri       = cache["tri"]

            alpha = cache["alpha"]             # [S]
            G     = cache["G"]                 # [B,S]
            cache["f"]                 # [B,1]
            xb    = cache["xb"]                # [B,S,Nx]
            Sxb   = cache["Sxb"]               # [B,S,Nx]
            A      = cache["A"]                # [S,Nx,Nx]
            A_invT = cache["A_inv_T"]          # [S,Nx,Nx]
            Omega  = cache["Omega"]            # [S,Nx,Nx]

            G.size(0)
            Pseg = 1 + Nx + Lt

            # ----- parse v -> (δa, δb, δK) ------------------------------------
            v_flat = v.reshape(-1).to(G)
            assert v_flat.numel() == S * Pseg, "incompatible v length for segments/packing"
            v_seg = v_flat.view(S, Pseg)
            δa = v_seg[:, 0]                    # [S]
            δb = v_seg[:, 1:1+Nx]               # [S,Nx]
            δK = v_seg[:, 1+Nx:]                # [S,Lt]

            # Build δA from lower-tri vector (zeros elsewhere)
            δA = torch.zeros(S, Nx, Nx, dtype=G.dtype, device=G.device)  # [S,Nx,Nx]
            δA[:, tri[0], tri[1]] = δK

            # ----- reusable factors -------------------------------------------
            factor = alpha.unsqueeze(0) * G     # [B,S]   = α_k G_k(x)
            g = -torch.einsum('bs,bsn->bn', factor, Sxb)  # ∇_x f(x)  [B,Nx]

            # ==================================================================
            # 1) δ from logits (a):  ∑_k δa_k α_k (∇G_k - ∇f)
            #     with ∇G_k = -G_k Sxb_k  and  ∇f = g
            # ==================================================================
            s_a = alpha * δa                    # [S]
            term_a1 = -torch.einsum('bs,bsn,s->bn', G, Sxb, s_a)    # -∑ s_a G Sxb
            term_a2 = -(s_a.sum()) * g                               # -⟨s_a,1⟩ g
            Jv_a = term_a1 + term_a2                                 # [B,Nx]

            # ==================================================================
            # 2) δ from means (b):
            #   grad = -∑ factor_k Sxb_k
            #   δgrad_b = -∑ [ (α G (Sxb·δb)) Sxb ] + ∑ [ factor · (Ω δb) ]
            # ==================================================================
            proj = torch.einsum('bsn,sn->bs', Sxb, δb)               # ⟨Sxb, δb⟩  [B,S]
            Jv_b1 = -torch.einsum('bs,bsn->bn', factor * proj, Sxb)  # -∑ αG⟨Sxb,δb⟩ Sxb
            Ωδb   = torch.einsum('sij,sj->si', Omega, δb)            # [S,Nx]
            Jv_b2 =  torch.einsum('bs,sn->bn', factor, Ωδb)          #  ∑ αG (Ω δb)
            Jv_b  = Jv_b1 + Jv_b2                                    # [B,Nx]

            # ==================================================================
            # 3) δ from lower-tri factor (K → A):
            #   δgrad_A = -∑ [ αG⟨T,δA⟩ Sxb ] - ∑ [ factor·(δA (Aᵀ xb)) ]
            #             -∑ [ factor·(A (δAᵀ xb)) ]
            #   where  T = A^{-T} - (x-b)(x-b)ᵀ A
            # ==================================================================
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)              # [B,S,Nx,Nx]
            T = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)

            inner = torch.einsum('bsij,sij->bs', T, δA)              # ⟨T,δA⟩ [B,S]
            Jv_k1 = -torch.einsum('bs,bsn->bn', factor * inner, Sxb)

            y = torch.einsum('sji,bsj->bsi', A, xb)                  # y = Aᵀ xb  [B,S,Nx]
            δA_y = torch.einsum('sij,bsj->bsi', δA, y)               # δA y       [B,S,Nx]
            Jv_k2a = -torch.einsum('bs,bsn->bn', factor, δA_y)

            δA_T_xb = torch.einsum('sji,bsj->bsi', δA, xb)           # δAᵀ xb     [B,S,Nx]
            A_δA_T_xb = torch.einsum('sij,bsj->bsi', A, δA_T_xb)     # A(δAᵀ xb)  [B,S,Nx]
            Jv_k2b = -torch.einsum('bs,bsn->bn', factor, A_δA_T_xb)

            Jv_k = Jv_k1 + Jv_k2a + Jv_k2b                           # [B,Nx]

            # ----- combine & format -------------------------------------------
            Jv = (Jv_a + Jv_b + Jv_k).to(self.dtype)                 # [B,Nx]
            return Jv if out_dim is not None else Jv.unsqueeze(1)    # [B,Nx] or [B,1,Nx]

    # Param VJP for gradient model: (J_{∂f/∂x,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def grad_analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product for the *gradient* model of P_Model:

            ∇_x f_b = - Σ_s α_s · G_{b,s} · Ω_s (x_b - b_s)   with  G_{b,s} = |det A_s|(2π)^(-Nx/2) e^{-½ (x_b-b_s)^T Ω_s (x_b-b_s)} and Ω_s = A_s A_s^T.

        Given a test tensor v(b,m) (or v(b,1,m)), returns

            g = (J_{∂f/∂x})^T · v   ∈ R^{1 × (S·Pseg)},   Pseg = 1 + Nx + Lt,   Lt = Nx(Nx+1)/2,

        packed per segment as [a | b(=Nx) | K_lower(=Lt)].

        Parameters
        ----------
        cache : dict
            From `build_cache`. Required keys:
            'alpha' [S], 'G' [B,S], 'xb' [B,S,Nx], 'Sxb' [B,S,Nx],
            'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'Omega' [S,Nx,Nx], 'tri' (lower-tri indices).
        v : torch.Tensor
            Shape (B,Nx) or (B,1,Nx).  (out_dim is accepted for API symmetry; O=1 here.)
        out_dim : int | None
            Ignored (single-output model).

        Returns
        -------
        torch.Tensor
            g with shape (1, S*Pseg), dtype == model dtype.
        """
        with torch.no_grad():
            # ----- cached tensors & constants ---------------------------------
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']             # [S]
            G     = cache['G']                 # [B,S]
            xb    = cache['xb']                # [B,S,Nx]
            Sxb   = cache['Sxb']               # [B,S,Nx]
            A      = cache['A']                # [S,Nx,Nx]
            A_invT = cache['A_inv_T']          # [S,Nx,Nx]
            Omega  = cache['Omega']            # [S,Nx,Nx]

            B = G.size(0)
            Pseg = 1 + Nx + Lt

            # ----- normalize v to [B,Nx] --------------------------------------
            if v.dim() == 3: v_flat = v.reshape(B, Nx)
            else:            v_flat = v.reshape(B, Nx)

            # ----- common intermediates ---------------------------------------
            # c_{b,s} := v_b^T · Sxb_{b,s}   (scalar per (b,s))
            c = torch.einsum('bm,bsm->bs', v_flat, Sxb)                 # [B,S]

            # factor_{b,s} := α_s · G_{b,s}
            factor = alpha.unsqueeze(0) * G                             # [B,S]

            # T_{b,s} := A_s^{-T} - (x_b-b_s)(x_b-b_s)^T A_s
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                 # [B,S,Nx,Nx]
            T = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)  # [B,S,Nx,Nx]

            # A^T xb  and  A^T v
            AT = A.transpose(-1, -2)                                    # [S,Nx,Nx]
            AT_xb = torch.einsum('sij,bsj->bsi', AT, xb)                # [B,S,Nx]
            AT_v  = torch.einsum('sij,bj->bsi',  AT, v_flat)            # [B,S,Nx]

            # Ω v
            Sv = torch.einsum('sij,bj->bsi', Omega, v_flat)             # [B,S,Nx]

            # ------------------------------------------------------------------
            # g_a : derivative wrt softmax logits a
            # ∂⟨v,∇f⟩/∂η_j = -α_j [ Σ_b G_{b,j} c_{b,j}  -  Σ_b Σ_s α_s G_{b,s} c_{b,s} ]
            # ------------------------------------------------------------------
            Gc_sum_s = (G * c).sum(dim=0)                               # [S]
            total    = (factor * c).sum()                               # scalar
            g_a_vec  = -alpha * (Gc_sum_s - total)                      # [S]

            # ------------------------------------------------------------------
            # g_b : derivative wrt means b_s ∈ R^{Nx}
            # v^T ∂(∇f)/∂b_s = -α_s [ c_{b,s} (G_s Sxb_s)  -  G_s (Ω_s v_b) ]
            # ------------------------------------------------------------------
            termA = torch.einsum('bs,bsn->sn', (G * c), Sxb)            # [S,Nx]
            termB = torch.einsum('bs,bsi->si', G, Sv)                   # [S,Nx]
            g_b_mat = (-alpha[:, None]) * termA + (alpha[:, None]) * termB   # [S,Nx]

            # ------------------------------------------------------------------
            # g_K : derivative wrt lower-tri A (packed as K_lower)
            # v^T ∂(∇f)/∂A_s = -α_s [ c_{b,s} G_s T_{b,s} + G_s ( v_b (A^T xb)_{b,s}^T + (x_b-b_s) (A^T v_b)_{b,s}^T ) ]
            # ------------------------------------------------------------------
            vwT  = torch.einsum('bi,bsj->bsij', v_flat, AT_xb)          # [B,S,Nx,Nx]
            xb_u = torch.einsum('bsi,bsj->bsij', xb,     AT_v)          # [B,S,Nx,Nx]

            gK_part1 = -torch.einsum('bs,bsij->sij', factor * c, T)     # [S,Nx,Nx]
            gK_part2 = -torch.einsum('bs,bsij->sij', factor, (vwT + xb_u))  # [S,Nx,Nx]
            gK_mat   = gK_part1 + gK_part2                              # [S,Nx,Nx]
            gK_lt    = gK_mat[:, tri[0], tri[1]]                        # [S,Lt]

            # ----- pack [a | b | K_lower]  →  (1, S*Pseg) --------------------
            g_a = g_a_vec[:, None]                                      # [S,1]
            g_seg = torch.cat((g_a, g_b_mat, gK_lt), dim=1)             # [S, Pseg]
            g_out = g_seg.view(1, S * Pseg).to(self.dtype).contiguous() # [1, S*Pseg]

            return g_out

    # Gauss–Newton/LM Hessian in θ for gradient model: J_{∂f/∂x,θ}ᵀ J_{∂f/∂x,θ}  [O,P,P]/[1,P,P]
    def grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton / LM Hessian for the *gradient* model of P_Model:

            H_grad = J_gradᵀ J_grad,   with  J_grad = ∂(∇_x f) / ∂θ,

        where f is the (single-output) PDF value, θ concatenates the per-segment
        parameters [a, b (Nx), K_lower (Lt)], and the gradient is w.r.t. inputs x.

        Notes
        -----
        * Packing per segment: [a, b (Nx), K_lower (Lt)] with Pseg = 1 + Nx + Lt,
        Lt = Nx·(Nx+1)/2 (lower-triangular entries of A).
        * This is GN/LM (JᵀJ), not the exact second derivative of any loss.
        * `out_dim` is present for API symmetry; P_Model has O=1 here.

        Returns
        -------
        H : torch.Tensor
            Shape (1, S*Pseg, S*Pseg), PSD; dtype matches model parameters.
        """
        with torch.no_grad():
            # ----- cached tensors & constants -------------------------------------
            Nx   = cache['Nx']
            S    = cache['S']
            Lt   = cache['Lt']
            tri  = cache['tri']                  # lower-tri indices (i>=j)

            alpha = cache['alpha']               # [S]
            G     = cache['G']                   # [B,S]
            cache['f']                   # [B,1]  (not used directly below)
            xb    = cache['xb']                  # [B,S,Nx]   (y := x - b)
            Sxb   = cache['Sxb']                 # [B,S,Nx]   (Ω y)
            A     = cache['A']                   # [S,Nx,Nx]  (lower-tri factor)
            A_invT= cache['A_inv_T']             # [S,Nx,Nx]
            Omega = cache['Omega']               # [S,Nx,Nx]

            B     = G.size(0)
            Pseg  = 1 + Nx + Lt

            # precompute factors used in multiple blocks
            factor = alpha.unsqueeze(0) * G      # [B,S]
            grad_f = -torch.einsum('bs,bsn->bn', factor, Sxb)   # ∇f(x) = -∑_k α_k G_k Ω_k (x-b_k)  -> [B,Nx]

            # ======================================================================
            # J_grad blocks: ∂(∇f)/∂θ   with shapes [B, Nx_out, S, *param_block*]
            # ----------------------------------------------------------------------
            # a-block: ∂(∇f)/∂a_j = α_j ( ∇G_j - ∇f ),  with  ∇G_j = -G_j Sxb_j
            # ======================================================================
            v_j    = -G.unsqueeze(-1) * Sxb                      # [B,S,Nx]
            J_a    = alpha.view(1, S, 1) * (v_j - grad_f[:, None, :])  # [B,S,Nx]
            J_a    = J_a.permute(0, 2, 1).contiguous().unsqueeze(-1)   # [B,Nx,S,1]

            # ======================================================================
            # b-block: ∂(∇f)/∂b_k = α_k G_k [ Ω_k - (Ω_k y_k)(Ω_k y_k)ᵀ ]
            # ======================================================================
            Sxb_outer = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)         # [B,S,Nx,Nx]
            J_b_full  = factor.view(B, S, 1, 1) * (Omega.unsqueeze(0) - Sxb_outer)  # [B,S,Nx,Nx]
            J_b       = J_b_full.permute(0, 2, 1, 3).contiguous()       # [B,Nx,S,Nx]

            # ======================================================================
            # K-block (lower-tri of A): ∂(∇f)/∂A_{ij}
            #   For y:=x-b, u:=Aᵀ y, Sxb:=Ω y:
            #   ∂(∇f)/∂A_{ij} = -αG [ (A^{-T})_{ij} Sxb  - y_i u_j Sxb  + y_i A_{:,j} + u_j e_i ]
            # ======================================================================
            u      = torch.einsum('sji,bsj->bsi', A, xb)                 # u = Aᵀ y   [B,S,Nx]
            SxbE   = Sxb.unsqueeze(3).unsqueeze(4)                       # [B,S,Nx,1,1]
            AinvE  = A_invT.unsqueeze(0).unsqueeze(2)                    # [1,S,1,Nx,Nx]
            termA  = SxbE * AinvE                                        # [B,S,Nx,I,J]
            YI     = xb.unsqueeze(2).unsqueeze(4)                        # [B,S,1,I,1]
            UJ     = u.unsqueeze(2).unsqueeze(3)                         # [B,S,1,1,J]
            termB  = YI * UJ * SxbE                                      # [B,S,Nx,I,J]
            A_mj   = A.unsqueeze(0).unsqueeze(3)                         # [1,S,Nx,1,J]  (row m, col j)
            termC  = YI * A_mj                                           # [B,S,Nx,I,J]
            eyeMI  = torch.eye(Nx, dtype=G.dtype, device=G.device).view(1,1,Nx,Nx,1)  # [1,1,M,I,1]
            termD  = eyeMI * UJ                                          # [B,S,Nx,I,J]

            J_K_5d = -factor.view(B, S, 1, 1, 1) * (termA - termB + termC + termD)    # [B,S,Nx,I,J]
            J_K_lt = J_K_5d[:, :, :, tri[0], tri[1]]                                  # [B,S,Nx,Lt]
            J_K    = J_K_lt.permute(0, 2, 1, 3).contiguous()                           # [B,Nx,S,Lt]

            # ----- concatenate along param structure dim ---------------------------
            # J_seg: [B, Nx, S, Pseg]
            J_seg  = torch.cat([J_a, J_b, J_K], dim=-1)
            J_flat = J_seg.view(B, Nx, S * Pseg)                                       # [B,Nx, S*Pseg]

            # ======================================================================
            # Accumulate H = Σ_{b,n} w_{b,n} · J[b,n,:]ᵀ J[b,n,:]
            # Supports weights of shapes: [B], [B,1], [B,Nx], [B,1,Nx], [B,Nx,1]
            # ======================================================================
            sw = cache.get('sample_weights', None)
            if sw is None:
                H = torch.einsum('bni,bnj->ij', J_flat, J_flat)                        # [P,P]
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:               w_eff = w[:, None].expand(B, Nx)       # [B,Nx]
                elif w.ndim == 2:
                    if   w.size(1) == 1:        w_eff = w[:, :1].expand(B, Nx)         # [B,1] -> [B,Nx]
                    elif w.size(1) == Nx:       w_eff = w                               # [B,Nx]
                    else:                        w_eff = w.squeeze(-1)[:, None].expand(B, Nx)
                elif w.ndim == 3:
                    if   w.size(2) == 1:        w_eff = w.squeeze(-1)                   # [B,Nx,1]->[B,Nx]
                    elif w.size(1) == 1:        w_eff = w[:, 0, :]                      # [B,1,Nx]->[B,Nx]
                    else:                        w_eff = w.reshape(B, -1).mean(-1, keepdim=True).expand(B, Nx)
                else:
                    w_eff = torch.ones(B, Nx, device=J_flat.device, dtype=J_flat.dtype)
                H = torch.einsum('bn,bni,bnj->ij', w_eff, J_flat, J_flat)               # [P,P]

            return H.unsqueeze(0).to(self.dtype).contiguous()                           # (1,P,P)

    # Diagonal of Gauss–Newton/LM Hessian in θ for gradient model  [O,P]/[1,P]
    def grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian for the *gradient* model of P_Model,
        re-using tensors prefetched in `build_cache`.

        Output semantics
        ----------------
        The gradient model outputs ∇f(x) ∈ ℝ^{Nx}. This routine accumulates
            diag(H) = Σ_b J_grad(b)^T W_b J_grad(b)   (diagonal only),
        where W_b can optionally weight each output component n=1..Nx.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain:
            'x' [B,Nx], 'alpha' [S], 'G' [B,S], 'f' [B,1],
            'xb' [B,S,Nx], 'Sxb' [B,S,Nx],
            'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'Omega' [S,Nx,Nx],
            'tri' (lower-triangular indices), and (optionally) 'sample_weights'.
        out_dim : int | None
            Present for API symmetry; ignored here (single-output PDF ⇒ O=1).

        Returns
        -------
        torch.Tensor
            Diagonal of the GN Hessian for the gradient model with shape (1, S*Pseg),
            dtype identical to the network parameters. Here Pseg = 1 + Nx + Lt with
            Lt = Nx*(Nx+1)//2. Packing per segment: [a, b (Nx), K_lower (Lt)].
        """
        with torch.no_grad():
            x   = cache['x']                 # [B,Nx] (device/dtype anchor)
            Nx  = cache['Nx']
            S   = cache['S']
            Lt  = cache['Lt']
            tri = cache['tri']

            alpha = cache['alpha']           # [S]
            G     = cache['G']               # [B,S]
            cache['f']               # [B,1]
            xb    = cache['xb']              # [B,S,Nx]
            v     = cache['Sxb']             # [B,S,Nx] = Ω (x-b)
            A     = cache['A']               # [S,Nx,Nx]
            AinvT = cache['A_inv_T']         # [S,Nx,Nx]
            Omega = cache['Omega']           # [S,Nx,Nx]

            B = x.size(0)
            Pseg = 1 + Nx + Lt

            # --------------------- map sample weights to [B,Nx] ---------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_bN = x.new_ones(B, Nx)                                     # [B,Nx]
            else:
                w = torch.as_tensor(w_raw, device=x.device, dtype=x.dtype)
                if w.ndim == 1:                                              # [B]
                    w_bN = w[:, None].expand(B, Nx)
                elif w.ndim == 2:
                    if     w.size(1) == 1:  w_bN = w[:, :1].expand(B, Nx)    # [B,1]
                    elif   w.size(1) == Nx:  w_bN = w                         # [B,Nx]
                    else:                   w_bN = w.mean(dim=1, keepdim=True).expand(B, Nx)
                else:  # accept e.g. [B,1,Nx] or similar; reduce sensibly
                    if w.size(-1) == Nx:
                        w_bN = w.reshape(B, -1, Nx).mean(dim=1)
                    else:
                        w_bN = x.new_ones(B, Nx)

            # --------------------- common intermediates -----------------------------
            # factor = α_k G_k  (per batch b and segment s)
            factor = (alpha.view(1, S) * G)                                   # [B,S]
            M2     = factor.pow(2)                                            # [B,S]

            # h = Σ_s (α_s G_s v_s)  (used in ∂∇f/∂a_k)
            h = (factor.unsqueeze(-1) * v).sum(dim=1)                         # [B,Nx]

            # u = A^T (x-b)  (per segment; batch-specific x-b)
            u = torch.einsum('bsi,sij->bsj', xb, A)                           # [B,S,Nx]

            # --------------------- a-block: ∂∇f/∂a_k -------------------------------
            # ∂∇f/∂a_k = - α_k ( G_k v_k - h ).  (sign irrelevant under square)
            za = factor.unsqueeze(-1) * v - alpha.view(1, S, 1) * h.unsqueeze(1)  # [B,S,Nx]
            diag_a = (w_bN[:, None, :] * za.pow(2)).sum(dim=(0, 2))                # [S]

            # --------------------- b-block: ∂∇f/∂b_k -------------------------------
            # ∂∇f/∂b_k = - α_k G_k ( v_k v_k^T - Ω_k )  ⇒ column-wise diag:
            # for component j: sum_n w_n [ v_n v_j - Ω_{n j} ]^2
            Svv   = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                 # [B,S]
            termA = v.pow(2) * Svv.unsqueeze(-1)                              # [B,S,Nx]
            z     = w_bN[:, None, :] * v                                      # [B,S,Nx]
            tB    = torch.einsum('snj,bsn->bsj', Omega, z)                    # [B,S,Nx]
            termB = 2.0 * v * tB                                              # [B,S,Nx]
            termC = torch.einsum('bn,snj,snj->bsj', w_bN, Omega, Omega)       # [B,S,Nx]
            diag_b = (M2.unsqueeze(-1) * (termA - termB + termC)).sum(dim=0)  # [S,Nx]

            # --------------------- K-block: ∂∇f/∂A_k (lower-tri) --------------------
            # Using the differential:
            #   d(αG v) = αG [ (A^{-T} - yy^T A) : dA ] v + αG [ dA (A^T y) + A (dA)^T y ]
            # with y = (x-b), v = Ω y, u = A^T y, and weighted ||·||² over n with w_bN.
            y      = xb                                                       # [B,S,Nx]
            outer  = y.unsqueeze(-1) * y.unsqueeze(-2)                        # [B,S,Nx,Nx] = yy^T
            T      = AinvT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)  # [B,S,Nx,Nx]

            # Precomputations for weighted norms
            Svv   = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                 # [B,S]
            wv_i  = w_bN[:, None, :] * v                                      # [B,S,Nx]
            t3v   = torch.einsum('bsn,snj->bsj', wv_i, A)                     # [B,S,Nx]  ( = A^T (w ⊙ v) )
            A_bs  = A.unsqueeze(0).expand(B, -1, -1, -1)                      # [B,S,Nx,Nx]
            w_i   = w_bN[:, None, :, None].expand(B, S, Nx, Nx)               # [B,S,Nx_i,Nx_j]

            term1 = T.pow(2) * Svv.unsqueeze(-1).unsqueeze(-1)                # [B,S,Nx,Nx]
            term2 = 2.0 * T * (u.unsqueeze(2) * wv_i.unsqueeze(-1))           # [B,S,Nx,Nx]
            term3 = 2.0 * T * (y.unsqueeze(-1) * t3v.unsqueeze(2))            # [B,S,Nx,Nx]
            term4 = (u.pow(2).unsqueeze(2).expand(-1,-1,Nx,-1)) * w_i         # [B,S,Nx,Nx]
            term5 = 2.0 * u.unsqueeze(2) * y.unsqueeze(-1) * w_i * A_bs       # [B,S,Nx,Nx]
            Ajcol2 = torch.einsum('bn,snj,snj->bsj', w_bN, A, A)              # [B,S,Nx]
            term6 = y.pow(2).unsqueeze(-1) * Ajcol2.unsqueeze(2)              # [B,S,Nx,Nx]

            sumN  = term1 + term2 + term3 + term4 + term5 + term6             # [B,S,Nx,Nx]
            diag_K_mat = (M2.unsqueeze(-1).unsqueeze(-1) * sumN).sum(dim=0)   # [S,Nx,Nx]
            diag_K = diag_K_mat[:, tri[0], tri[1]]                             # [S,Lt]

            # --------------------- pack per segment → (1, S*Pseg) -------------------
            diag = torch.cat([diag_a[:, None], diag_b, diag_K], dim=1)        # [S,Pseg]
            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Input‑Hessian map (∂²f/∂x²) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for input-Hessian map: (J_{∂²f/∂x²,θ} · v)  [B,O,Nx,Nx]/[B,Nx,Nx]
    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        import torch
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']           # [S]
            G     = cache['G']               # [B,S]
            xb    = cache['xb']              # [B,S,Nx]
            Sxb   = cache['Sxb']             # [B,S,Nx]
            A      = cache['A']              # [S,Nx,Nx]
            A_invT = cache['A_inv_T']        # [S,Nx,Nx]
            Omega  = cache['Omega']          # [S,Nx,Nx]

            G.size(0)
            Pseg = 1 + Nx + Lt

            # ----- unpack v: [S*Pseg] -> (v_a [S], v_b [S,Nx], v_K [S,Lt]) -----
            v_flat = v.to(G).reshape(-1)
            assert v_flat.numel() == S * Pseg, "incompatible v length"
            v_seg = v_flat.view(S, Pseg)
            v_a = v_seg[:, 0]                # [S]
            v_b = v_seg[:, 1:1+Nx]           # [S,Nx]
            v_K = v_seg[:, 1+Nx:]            # [S,Lt]

            # ----- common terms ------------------------------------------------
            # T_k(b) := Sxb_k Sxb_k^T - Omega_k
            T = torch.einsum('bsi,bsj->bsij', Sxb, Sxb) - Omega.unsqueeze(0)     # [B,S,Nx,Nx]
            factor = alpha.unsqueeze(0) * G                                      # [B,S]

            # ===================================================================
            # a-block  (softmax coupling): δα_k = α_k (v_a_k - <α, v_a>)
            # δH_a = Σ_k α_k v_a_k H_k  - (<α, v_a>) · H
            # where H_k = G_k T_k and H = Σ_k α_k H_k
            # ===================================================================
            alpha_dot_va = torch.dot(alpha, v_a)                                  # scalar
            t_a1 = torch.einsum('bs,bsij->bij', factor * v_a.unsqueeze(0), T)     # Σ α G v_a T
            Htot = torch.einsum('bs,bsij->bij', factor,                 T)        # Σ α G T
            t_a  = t_a1 - alpha_dot_va * Htot                                     # [B,Nx,Nx]

            # ===================================================================
            # b-block:
            # δG_b = G * (Sxb · v_b)
            # δT_b = - (Ω v_b) Sxbᵀ - Sxb (Ω v_b)ᵀ
            # ===================================================================
            sdot = torch.einsum('bsn,sn->bs', Sxb, v_b)                            # [B,S]
            t_b1 = torch.einsum('bs,bsij->bij', factor * sdot, T)                  # via δG
            vOm  = torch.einsum('sij,sj->si', Omega, v_b)                          # [S,Nx]
            t_b2 = - ( torch.einsum('bs,si,bsj->bij', factor, vOm, Sxb)
                    + torch.einsum('bs,bsi,sj->bij', factor, Sxb, vOm) )
            t_b  = t_b1 + t_b2                                                     # [B,Nx,Nx]

            # ===================================================================
            # K-block (lower-tri entries of A):
            # δG_K = G * ⟨A^{-T} - (x-b)(x-b)^T A , δA⟩
            # ΔΩ   = δA Aᵀ + A δAᵀ,   δSxb = ΔΩ (x-b)
            # δT_K = (δSxb) Sxbᵀ + Sxb (δSxb)ᵀ - ΔΩ
            # δH_K = Σ_k α_k [ δG_K T_k + G_k δT_K ]
            # ===================================================================
            dA  = torch.zeros_like(A)
            dA[:, tri[0], tri[1]] = v_K                                           # [S,Nx,Nx]

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                            # [B,S,Nx,Nx]
            Tg = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)    # [B,S,Nx,Nx]
            dG = G * torch.einsum('bsij,sij->bs', Tg, dA)                          # [B,S]

            t_kG = torch.einsum('bs,bsij->bij', alpha.unsqueeze(0) * dG, T)        # [B,Nx,Nx]

            At  = A.transpose(-1, -2)
            dAt = dA.transpose(-1, -2)
            DO  = torch.einsum('sik,skj->sij', dA, At) + torch.einsum('sik,skj->sij', A, dAt)  # [S,Nx,Nx]
            dSxb = torch.einsum('sij,bsj->bsi', DO, xb)                                           # [B,S,Nx]
            dT   = ( torch.einsum('bsi,bsj->bsij', dSxb, Sxb)
                + torch.einsum('bsi,bsj->bsij', Sxb, dSxb)
                - DO.unsqueeze(0) )
            t_kT = torch.einsum('bs,bsij->bij', factor, dT)                         # [B,Nx,Nx]

            out = t_a + t_b + t_kG + t_kT
            out = 0.5 * (out + out.transpose(-1, -2))                               # symmetrize
            if out_dim is not None:
                # P_Model is single-output (O=1), so out_dim must be 0
                assert out_dim == 0, f"P_Model has O=1, but out_dim={out_dim}"
                return out                                                          # [B, Nx, Nx]
            return out.unsqueeze(1)                                                 # [B,1,Nx,Nx]

    # Param VJP for input-Hessian map: (J_{∂²f/∂x²,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        """
        Vector-Jacobian product with the x-Hessian of P_Model's forward map.

        Given a batch-aligned weight tensor w (one Hessian weight per sample),
        this returns the VJP over the parameter vector θ packed per segment as:
            [ a ,  b (Nx) ,  K_lower (Lt) ]    with  Lt = Nx*(Nx+1)//2.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must provide:
            'alpha' [S], 'G' [B,S], 'xb' [B,S,Nx], 'Sxb' [B,S,Nx],
            'Omega' [S,Nx,Nx], 'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'tri' (lower-tri indices),
            plus 'Nx','S','Lt'.
        w : torch.Tensor
            Weight over Hessian entries, shape [B,Nx,Nx] or [B,1,Nx,Nx].
        out_dim : int | None
            Present for API symmetry (P_Model has O=1); ignored.

        Returns
        -------
        torch.Tensor
            Shape (1, S * (1+Nx+Lt)), dtype identical to network parameters.
            Packing per segment: [a,  b (Nx),  K_lower (Lt)].
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']               # [S]
            G     = cache['G']                   # [B,S]
            xb    = cache['xb']                  # [B,S,Nx]
            Sxb   = cache['Sxb']                 # [B,S,Nx]   (v := Ω(x-b))
            Omega = cache['Omega']               # [S,Nx,Nx]
            A     = cache['A']                   # [S,Nx,Nx]
            AinvT = cache['A_inv_T']             # [S,Nx,Nx]

            B = G.size(0)

            # ----- normalise w to [B,Nx,Nx] ---------------------------------------
            w = w.to(G)
            if w.ndim == 4: w = w.view(B, -1, Nx, Nx)[:, 0]   # [B,1,Nx,Nx] -> [B,Nx,Nx]
            w = 0.5 * (w + w.transpose(-1, -2))  # consume only the symmetric part

            # ======================================================================
            # Helpers: contractions with the Hessian kernel H_k = α_k G_k ( v vᵀ - Ω_k )
            # ======================================================================
            # s1[b,k] = vᵀ w v
            wv  = torch.einsum('bnm,bsm->bsn', w, Sxb)                      # [B,S,Nx]
            s1  = (Sxb * wv).sum(dim=-1)                                   # [B,S]

            # s2[b,k] = tr(w Ω_k)  (Ω is symmetric; use smn to mirror einsum layout)
            s2  = torch.einsum('bnm,smn->bs', w, Omega)                    # [B,S]

            c1  = s1 - s2                                                  # [B,S]
            c0  = G * c1                                                   # [B,S]  (no α)

            # Total contraction with H(x):  c_tot[b] = Σ_k α_k c0[b,k]
            c_tot = torch.einsum('bs,s->b', c0, alpha)                      # [B]

            # ======================================================================
            # a-block : ∂/∂a_l 〈w , H〉  = α_l ( 〈w , H_l^0〉 - 〈w , H〉 )
            # where H_l^0 = G_l (v_l v_lᵀ - Ω_l)
            # ======================================================================
            Ja = torch.einsum('s,bs->s', alpha, c0 - c_tot[:, None])        # [S]

            # ======================================================================
            # b-block : α_k G_k [ c1 v  -  Ω ( (w + wᵀ) v ) ]
            # ======================================================================
            wTv   = torch.einsum('bmn,bsm->bsn', w.transpose(-2, -1), Sxb)  # [B,S,Nx]
            Omega_wv = torch.einsum('sij,bsj->bsi', Omega, wv + wTv)        # [B,S,Nx]
            factor = (alpha.unsqueeze(0) * G)                                # [B,S]
            Jb = torch.einsum('bs,bsi->si', factor, c1[..., None]*Sxb - Omega_wv)  # [S,Nx]

            # ======================================================================
            # K/A-block :
            #   〈w , ∂ H_k^0 / ∂A 〉
            #   = (tr(w (v vᵀ - Ω)))* ∂G/∂A  +  G * ∂/∂A tr(w (v vᵀ - Ω))
            #
            # with
            #   ∂G/∂A = G [ A^{-T} - (x-b)(x-b)ᵀ A ]  := G * T
            #   ∂/∂Ω tr(w v vᵀ) = (x-b) vᵀ (w + wᵀ)   (as a matrix, before mapping to A)
            #   ∂/∂Ω tr(w Ω)    = wᵀ
            # and the Ω→A pullback: dΩ = A dAᵀ + dA Aᵀ ⇒ grad_A = (GΩ + GΩᵀ) A
            # ======================================================================
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                     # [B,S,Nx,Nx]  Q=(x-b)(x-b)ᵀ
            T = AinvT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)   # [B,S,Nx,Nx]

            M       = w + w.transpose(-2, -1)                               # [B,Nx,Nx]
            uvT     = xb.unsqueeze(-1) * Sxb.unsqueeze(-2)                  # [B,S,Nx,Nx]  u vᵀ
            GΩ_s1   = torch.einsum('bsij,bjn->bsin', uvT, M)                # [B,S,Nx,Nx]
            GΩ_s2   = w.transpose(-2, -1)[:, None, :, :].expand(B, S, Nx, Nx)  # [B,S,Nx,Nx]
            GΩ_L    = GΩ_s1 - GΩ_s2                                         # [B,S,Nx,Nx]
            E_sym   = GΩ_L + GΩ_L.transpose(-1, -2)                         # [B,S,Nx,Nx]
            EA      = torch.einsum('bsij,sjk->bsik', E_sym, A)              # [B,S,Nx,Nx]

            gA = factor[..., None, None] * ( c1[..., None, None]*T + EA )   # [B,S,Nx,Nx]
            JK = gA[:, :, tri[0], tri[1]].sum(dim=0)                        # [S,Lt]

            # ----- pack to (1, S*Pseg) -------------------------------------------
            Pseg = 1 + Nx + Lt
            Jseg = torch.cat([Ja[:, None], Jb, JK], dim=1)                  # [S,Pseg]
            return Jseg.reshape(1, S*Pseg).to(self.dtype).contiguous()

    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Jacobian of the input-Hessian map with respect to parameters.

        Returns ``[B,1,Nx,Nx,P]`` for ``out_dim is None`` and
        ``[B,Nx,Nx,P]`` for a selected output.  Parameter packing is OSTP, per
        segment ``[a_logit | b[0:Nx] | K_lower[0:Lt]]``.
        """
        with torch.no_grad():
            Nx     = cache['Nx']
            S      = cache['S']
            Lt     = cache['Lt']
            tri    = cache['tri']

            alpha  = cache['alpha']
            G      = cache['G']
            xb     = cache['xb']
            u      = cache['Sxb']
            A      = cache['A']
            AinvT  = cache['A_inv_T']
            Omega  = cache['Omega']

            B      = G.size(0)
            Pseg   = 1 + Nx + Lt
            alphaG = alpha.unsqueeze(0) * G

            H_core = torch.einsum('bsi,bsj->bsij', u, u) - Omega.unsqueeze(0)
            H_mix  = torch.einsum('bs,bsij->bij', alphaG, H_core)

            # a-logit block: alpha_s (G_s H_core_s - H_mix)
            J_a = alpha.view(1, S, 1, 1) * (G[:, :, None, None] * H_core - H_mix[:, None, :, :])

            # b block: alpha_s G_s [u_p H_core - Omega[:,p] u^T - u Omega[p,:]]
            term1 = H_core.unsqueeze(-1) * u.unsqueeze(-2).unsqueeze(-2)
            term2 = Omega.unsqueeze(0).unsqueeze(3) * u.unsqueeze(2).unsqueeze(-1)
            term3 = u.unsqueeze(-1).unsqueeze(-1) * Omega.transpose(-2, -1).unsqueeze(0).unsqueeze(2)
            J_b = alphaG.view(B, S, 1, 1, 1) * (term1 - term2 - term3)

            # A/lower-tri block.
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
            Z     = AinvT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
            Zlow  = Z[:, :, tri[0], tri[1]]

            AT       = A.transpose(-1, -2)
            av       = torch.einsum('sji,bsj->bsi', A, xb)
            av_sel   = av[:, :, tri[1]]
            A_col_q  = A[:, :, tri[1]]
            AT_row_q = AT[:, tri[1], :].permute(0, 2, 1).contiguous()
            eye      = torch.eye(Nx, device=A.device, dtype=A.dtype)
            E_p      = eye[:, tri[0]]

            J_A_prod = (alphaG[:, :, None] * Zlow).unsqueeze(-2).unsqueeze(-2) * H_core.unsqueeze(-1)

            s1  = av_sel[..., None, :] * E_p[None, None, :, :]
            s1 += A_col_q.unsqueeze(0) * xb[:, :, tri[0]].unsqueeze(-2)
            dT  = (s1.unsqueeze(-2) * u[:, :, None, :, None])
            dT += (u[:, :, :, None, None] * s1.unsqueeze(-3))

            dOm  = E_p[None, :, None, :] * AT_row_q.unsqueeze(1)
            dOm += A_col_q.unsqueeze(2) * E_p[None, None, :, :]
            J_K = J_A_prod + alphaG.view(B, S, 1, 1, 1) * (dT - dOm.unsqueeze(0))

            J_seg = torch.cat([
                J_a.permute(0, 2, 3, 1).contiguous().unsqueeze(1).unsqueeze(-1),
                J_b.permute(0, 2, 3, 1, 4).contiguous().unsqueeze(1),
                J_K.permute(0, 2, 3, 1, 4).contiguous().unsqueeze(1),
            ], dim=-1)
            J = J_seg.view(B, 1, Nx, Nx, S * Pseg).to(self.dtype).contiguous()
            return J[:, 0] if out_dim is not None else J

    # Gauss–Newton/LM Hessian in θ for input-Hessian map: JᵀJ  [O,P,P]/[1,P,P]
    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """Gauss-Newton Hessian for the input-Hessian map, using the cached analytic Jacobian."""
        with torch.no_grad():
            J = self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=None)
            sw = cache.get('sample_weights', None)
            if sw is None:
                return torch.einsum('bonmp,bonmq->opq', J, J).to(self.dtype).contiguous()

            B, O, Nx, _, _ = J.shape
            w = torch.as_tensor(sw, device=J.device, dtype=J.dtype)
            if w.ndim == 1:
                w = w[:, None, None, None].expand(B, O, Nx, Nx)
            elif w.ndim == 2:
                if w.size(1) == 1:
                    w = w[:, :1].unsqueeze(-1).unsqueeze(-1).expand(B, O, Nx, Nx)
                elif w.size(1) == Nx:
                    w = w[:, None, :, None].expand(B, O, Nx, Nx)
                else:
                    w = w.reshape(B, -1).mean(dim=1)[:, None, None, None].expand(B, O, Nx, Nx)
            elif w.ndim == 3:
                if w.shape == (B, Nx, Nx):
                    w = w[:, None]
                else:
                    w = w.reshape(B, -1).mean(dim=1)[:, None, None, None].expand(B, O, Nx, Nx)
            elif w.ndim == 4:
                w = w[:, :1]
            else:
                w = torch.ones((B, O, Nx, Nx), device=J.device, dtype=J.dtype)
            return torch.einsum('bonm,bonmp,bonmq->opq', w, J, J).to(self.dtype).contiguous()

    # Diagonal of Gauss–Newton/LM Hessian in θ for input-Hessian map  [O,P]/[1,P]
    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """Diagonal of the Gauss-Newton Hessian for the input-Hessian map."""
        with torch.no_grad():
            J = self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=None)
            sw = cache.get('sample_weights', None)
            if sw is None:
                return torch.einsum('bonmp,bonmp->op', J, J).to(self.dtype).contiguous()

            B, O, Nx, _, _ = J.shape
            w = torch.as_tensor(sw, device=J.device, dtype=J.dtype)
            if w.ndim == 1:
                w = w[:, None, None, None].expand(B, O, Nx, Nx)
            elif w.ndim == 2:
                if w.size(1) == 1:
                    w = w[:, :1].unsqueeze(-1).unsqueeze(-1).expand(B, O, Nx, Nx)
                elif w.size(1) == Nx:
                    w = w[:, None, :, None].expand(B, O, Nx, Nx)
                else:
                    w = w.reshape(B, -1).mean(dim=1)[:, None, None, None].expand(B, O, Nx, Nx)
            elif w.ndim == 3:
                if w.shape == (B, Nx, Nx):
                    w = w[:, None]
                else:
                    w = w.reshape(B, -1).mean(dim=1)[:, None, None, None].expand(B, O, Nx, Nx)
            elif w.ndim == 4:
                w = w[:, :1]
            else:
                w = torch.ones((B, O, Nx, Nx), device=J.device, dtype=J.dtype)
            return torch.einsum('bonm,bonmp,bonmp->op', w, J, J).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Laplacian / trace(∂²f/∂x²) family (Note: grad_grad_trace == Laplacian):
    # ------------------------------------------------------------------

    # Laplacian (trace of input Hessian) of f from cache: tr_x(∂²f/∂x²)  [B,O]/[B]
    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        """
        Compute the trace of the Hessian matrix (Laplacian w.r.t. inputs x) using
        pre-computed tensors from cache.

        For the P_Model (single output), the closed form is
            Δf(x) = ∑_k α_k G_k(x) [ ||Ω_k (x - b_k)||² - tr(Ω_k) ].

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'alpha' [S], 'G' [B,S], 'Sxb' [B,S,Nx],
            and 'Omega' [S,Nx,Nx].
        out_dim : int | None
            Present for API symmetry with G_Model.
                * None - return shape (B, 1)
                * k    - return (B,)     (ignored here; O=1)

        Returns
        -------
        torch.Tensor
            Trace (Laplacian) with shapes described above.
        """
        with torch.no_grad():
            alpha = cache['alpha']            # [S]
            G     = cache['G']                # [B,S]
            Sxb   = cache['Sxb']              # [B,S,Nx] = Ω(x-b)
            Omega = cache['Omega']            # [S,Nx,Nx]

            # ||Ω(x-b)||^2 per component and batch
            norm_Sxb2 = (Sxb * Sxb).sum(dim=-1)                     # [B,S]

            # tr(Ω) per component
            tr_Omega = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1) # [S]

            # Laplacian: sum_k α_k G_k [ ||Ω(x-b)||^2 - tr(Ω_k) ]
            factor = alpha.unsqueeze(0) * G                         # [B,S]
            L = (factor * (norm_Sxb2 - tr_Omega.unsqueeze(0))).sum(dim=1)  # [B]

            L = L.unsqueeze(1).to(self.dtype).contiguous()          # [B,1]
            return L if out_dim is None else L[:, 0]

    # Param JVP for Laplacian: (J_{tr H,θ} · v)  [B,O]/[B]
    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        Hv = self.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)
        # accept either (B,Nx,Nx) or (B,1,Nx,Nx)
        if Hv.dim() == 3:
            # Single-output mode (out_dim specified): Hv is (B,Nx,Nx)
            tr = Hv.diagonal(dim1=-2, dim2=-1).sum(-1)          # (B,)
            return tr                                           # (B,)
        elif Hv.dim() == 4:
            # Multi-output mode (out_dim=None): Hv is (B,1,Nx,Nx) for P_Model
            tr = Hv.diagonal(dim1=-2, dim2=-1).sum(-1)          # (B,1)
            return tr                                           # (B,1)
        else:
            raise RuntimeError("Unexpected shape from grad_grad_analytic_jvp_from_cache")

    # Param VJP for Laplacian: (J_{tr H,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_trace_analytic_vjp_from_cache(self, cache, a, out_dim=None):
        Nx = cache["Nx"]
        # ensure (B,1)
        a2d = a if a.dim() == 2 else a.unsqueeze(-1)
        # build W = a * I_Nx per batch (and per output = 1)
        I = torch.eye(Nx, dtype=a2d.dtype, device=a2d.device)    # (Nx,Nx)
        W = a2d[..., None, None] * I                             # (B,1,Nx,Nx)
        # Hessian VJP accepts (B,Nx,Nx) or (B,1,Nx,Nx); both are fine
        return self.grad_grad_analytic_vjp_from_cache(cache, W.squeeze(1), out_dim=out_dim)

    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Jacobian of the Hessian trace/Laplacian with respect to parameters.

        Returns ``[B,1,P]`` for ``out_dim is None`` and ``[B,P]`` for a
        selected output, with the same OSTP packing as the other cached
        Jacobians.
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']
            alpha     = cache['alpha']
            G         = cache['G']
            xb        = cache['xb']
            Sxb       = cache['Sxb']
            A         = cache['A']
            AinvT     = cache['A_inv_T']
            Omega     = cache['Omega']

            B     = G.size(0)
            Pseg  = 1 + Nx + Lt
            factor = alpha.unsqueeze(0) * G

            trOmega = Omega.diagonal(dim1=-2, dim2=-1).sum(-1)
            Q       = (Sxb * Sxb).sum(dim=-1) - trOmega.unsqueeze(0)
            L       = (factor * Q).sum(dim=1, keepdim=True)

            J_a = alpha * (G * Q - L)

            OSxb = torch.einsum('sij,bsj->bsi', Omega, Sxb)
            J_b  = factor.unsqueeze(-1) * (Q.unsqueeze(-1) * Sxb - 2.0 * OSxb)

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
            Tmat  = AinvT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
            Z1    = torch.einsum('sij,bsjk->bsik', Omega, outer)
            Z2    = torch.einsum('bsij,sjk->bsik', outer, Omega)
            I     = torch.eye(Nx, dtype=A.dtype, device=A.device).view(1, 1, Nx, Nx)
            ZA    = torch.einsum('bsij,sjk->bsik', (Z1 + Z2 - I), A)
            J_K_full = factor.view(B, S, 1, 1) * (Q.view(B, S, 1, 1) * Tmat + 2.0 * ZA)
            J_K = J_K_full[:, :, tri[0], tri[1]]

            J_seg = torch.cat([J_a.unsqueeze(-1), J_b, J_K], dim=2)
            J = J_seg.view(B, 1, S * Pseg).to(self.dtype).contiguous()
            return J[:, 0] if out_dim is not None else J

    # Gauss–Newton/LM Hessian in θ for Laplacian: J_{tr H,θ}ᵀ J_{tr H,θ}  [O,P,P]/[1,P,P]
    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton Hessian for the Hessian trace, re-using tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain:
            'alpha'    [S],              'G'       [B,S],
            'xb'       [B,S,Nx],         'Sxb'     [B,S,Nx],
            'A'        [S,Nx,Nx],        'A_inv_T' [S,Nx,Nx],
            'Omega'    [S,Nx,Nx],        'tri'     (lower-tri indices),
            and (optionally) 'sample_weights'.
        out_dim : int | None
            Present for API symmetry; P_Model currently has O=1.

        Returns
        -------
        torch.Tensor
            Gauss-Newton Hessian H_trace with shape (1, S*Pseg, S*Pseg), dtype identical
            to the network parameters.  Here Pseg = 1 + Nx + Lt with Lt = Nx·(Nx+1)/2.
            Packing per segment: [a, b (Nx), K_lower (Lt)].
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']
            alpha     = cache['alpha']            # [S]
            G         = cache['G']                # [B,S]
            xb        = cache['xb']               # [B,S,Nx]
            Sxb       = cache['Sxb']              # [B,S,Nx]
            A         = cache['A']                # [S,Nx,Nx]
            A_invT    = cache['A_inv_T']          # [S,Nx,Nx]
            Omega     = cache['Omega']            # [S,Nx,Nx]

            B     = G.size(0)
            O_tot = cache.get('O', 1)             # single-output PDF
            Pseg  = 1 + Nx + Lt

            # ----- Laplacian pieces: Q = ||Ω(x-b)||^2 - tr(Ω),  L = Σ_s α_s G_s Q_s -----
            normSxb2 = (Sxb * Sxb).sum(dim=-1)                         # [B,S]
            trOmega  = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1)    # [S]
            Q        = normSxb2 - trOmega.unsqueeze(0)                 # [B,S]
            L        = (alpha.unsqueeze(0) * G * Q).sum(dim=1, keepdim=True)  # [B,1]

            # ----- Jacobian blocks wrt parameters (a_logits, b, A_lower) --------------
            # J_a: ∂L/∂a_k = α_k ( G_k Q_k - L )
            J_a = alpha * (G * Q - L)                                  # [B,S]

            # J_b: ∂L/∂b_k = α_k G_k [ Q_k Sxb_k - 2 Ω_k Sxb_k ]
            OSxb = torch.einsum('sij,bsj->bsi', Omega, Sxb)            # [B,S,Nx]
            J_b  = (alpha.unsqueeze(0) * G).unsqueeze(-1) * (Q.unsqueeze(-1) * Sxb - 2.0 * OSxb)  # [B,S,Nx]

            # J_K (A-lower): ∂(GQ)/∂A = G [ Q T + 2 G_Q A ]
            #   T   = A^{-T} - (x-b)(x-b)^T A
            #   G_Q = Ω (x-b)(x-b)^T + (x-b)(x-b)^T Ω - I
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                              # [B,S,Nx,Nx]
            T     = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)   # [B,S,Nx,Nx]
            GQ_1  = torch.einsum('sij,bsjk->bsik', Omega, outer)                     # [B,S,Nx,Nx]
            GQ_2  = torch.einsum('bsij,sjk->bsik', outer, Omega)                     # [B,S,Nx,Nx]
            I     = torch.eye(Nx, dtype=A.dtype, device=A.device).expand(B, S, Nx, Nx)
            G_Q   = GQ_1 + GQ_2 - I                                                  # [B,S,Nx,Nx]
            term1 = Q.unsqueeze(-1).unsqueeze(-1) * T                                 # [B,S,Nx,Nx]
            term2 = 2.0 * torch.einsum('bsij,sjk->bsik', G_Q, A)                      # [B,S,Nx,Nx]
            J_K_full = (alpha.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) *
                        G.unsqueeze(-1).unsqueeze(-1)) * (term1 + term2)              # [B,S,Nx,Nx]
            J_K = J_K_full[:, :, tri[0], tri[1]]                                      # [B,S,Lt]

            # ----- pack OSTP: [B,1,S*Pseg] -------------------------------------------
            J_seg  = torch.cat([J_a.unsqueeze(-1), J_b, J_K], dim=2)                  # [B,S,Pseg]
            J_flat = J_seg.view(B, 1, S * Pseg)                                       # [B,1,SP]

            # ----- accumulate H = Σ_b w · JᵀJ ----------------------------------------
            w = cache.get('sample_weights')
            if w is None:
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)                      # [1,SP,SP]
            else:
                w = torch.as_tensor(w, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                        w_eff = w[:, None]           # [B,1]
                elif w.ndim == 2 and w.size(1) == O_tot: w_eff = w[:, :1]             # [B,1]
                else:                                    w_eff = w                     # assume [B,1] or [B,O]
                H = torch.einsum('by,byi,byj->yij', w_eff, J_flat, J_flat)            # [1,SP,SP]

            return H.to(self.dtype).contiguous()

    # Diagonal of Gauss–Newton/LM Hessian in θ for Laplacian  [O,P]/[1,P]
    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton Hessian for the Hessian trace, re-using tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'alpha', 'G', 'f', 'xb', 'Sxb', 'A', 'A_inv_T',
            'Omega', 'tri' and (optionally) 'sample_weights'.
        out_dim : int | None
            Present for API symmetry; ignored here (P_Model has O=1).

        Returns
        -------
        torch.Tensor
            Diagonal of H_trace with shape (1, S*Pseg), dtype identical to the network
            parameters.  Here  Pseg = 1 + Nx + Lt,  Lt = Nx·(Nx+1)/2.
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']            # [S]
            G     = cache['G']                # [B,S]
            cache['f']                # [B,1]
            xb    = cache['xb']               # [B,S,Nx]
            Sxb   = cache['Sxb']              # [B,S,Nx]
            A      = cache['A']               # [S,Nx,Nx] (lower-tri)
            A_invT = cache['A_inv_T']         # [S,Nx,Nx]
            Omega  = cache['Omega']           # [S,Nx,Nx]

            B     = G.size(0)
            Pseg  = 1 + Nx + Lt

            # ------------------------------ weights ------------------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_b = G.new_ones(B)                        # per-sample weights [B]
            else:
                w = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if   w.ndim == 1:            w_b = w                              # [B]
                elif w.ndim == 2:            w_b = w.squeeze(-1) if w.size(1)==1 else w.mean(dim=1)
                else:                         w_b = w.view(B, -1).mean(dim=1)      # collapse to [B]

            # ---------------------- Laplacian per component ----------------------
            trOmega   = Omega.diagonal(dim1=-2, dim2=-1).sum(-1)                  # [S]
            Sxb_norm2 = (Sxb * Sxb).sum(dim=-1)                                    # [B,S]
            L         = Sxb_norm2 - trOmega[None, :]                               # [B,S]
            u         = G * L                                                      # [B,S]
            Ttot      = torch.einsum('s,bs->b', alpha, u)                          # [B]
            factor    = alpha.unsqueeze(0) * G                                     # [B,S]   = α ⊙ G

            # ----------------------------- a-block -------------------------------
            # ∂T/∂a_k = α_k (u_k - T),   where u_k = G_k · (||Ω(x-b)||² - tr Ω)
            da_sq = (alpha.unsqueeze(0) * (u - Ttot[:, None])).pow(2)              # [B,S]
            diag_a = torch.einsum('b,bs->s', w_b, da_sq)                           # [S]

            # ----------------------------- b-block -------------------------------
            # ∂T/∂b_k = α_k G_k [ L_k · Sxb_k - 2 · Ω_k Sxb_k ]
            S2xb  = torch.einsum('sij,bsj->bsi', Omega, Sxb)                       # [B,S,Nx]
            db    = factor.unsqueeze(-1) * (L.unsqueeze(-1) * Sxb - 2.0 * S2xb)    # [B,S,Nx]
            diag_b = torch.einsum('b,bsn->sn', w_b, db.pow(2))                     # [S,Nx]

            # ----------------------------- K-block -------------------------------
            # ∂T/∂A_k = α_k G_k [ L_k · (A^{-T} - (x-b)(x-b)^T A) + 2(ΩX + XΩ - I)A ],
            # with X = (x-b)(x-b)^T.  Then pick lower-tri entries.
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                             # [B,S,Nx,Nx]  = X
            Tmat  = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A) # [B,S,Nx,Nx]
            I     = torch.eye(Nx, dtype=A.dtype, device=A.device).view(1,1,Nx,Nx)  # [1,1,Nx,Nx]
            Z1    = torch.einsum('sij,bsjk->bsik', Omega, outer)                   # [B,S,Nx,Nx]  = ΩX
            Z2    = torch.einsum('bsij,sjk->bsik', outer, Omega)                   # [B,S,Nx,Nx]  = XΩ
            ZA    = torch.einsum('bsij,sjk->bsik', (Z1 + Z2 - I), A)               # [B,S,Nx,Nx]

            gK_mat = factor.view(B,S,1,1) * (L.view(B,S,1,1) * Tmat + 2.0 * ZA)    # [B,S,Nx,Nx]
            gK_lt  = gK_mat[:, :, tri[0], tri[1]]                                  # [B,S,Lt]
            diag_K = torch.einsum('b,bsl->sl', w_b, gK_lt.pow(2))                  # [S,Lt]

            # --------------------------- pack & return ---------------------------
            diag = torch.cat([diag_a[:, None], diag_b, diag_K], dim=1)             # [S, Pseg]
            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    def _coerce_weighted_trace_matrix(self, cache, Wb, out_dim=None):
        G = cache['G']
        B = G.size(0)
        Nx = cache['Nx']
        if Wb is None:
            return torch.eye(Nx, dtype=G.dtype, device=G.device).expand(B, Nx, Nx)
        W = torch.as_tensor(Wb, device=G.device, dtype=G.dtype)
        if W.ndim == 2:
            if W.shape != (Nx, Nx):
                raise ValueError(f"expected Wb shape ({Nx},{Nx}), got {tuple(W.shape)}")
            return W.unsqueeze(0).expand(B, Nx, Nx)
        if W.ndim == 3:
            if W.shape[-2:] != (Nx, Nx):
                raise ValueError(f"expected Wb trailing shape ({Nx},{Nx}), got {tuple(W.shape)}")
            if W.size(0) == 1 and B != 1:
                return W.expand(B, Nx, Nx)
            if W.size(0) != B:
                raise ValueError(f"expected Wb batch {B}, got {W.size(0)}")
            return W
        if W.ndim == 4:
            if W.shape[-2:] != (Nx, Nx):
                raise ValueError(f"expected Wb trailing shape ({Nx},{Nx}), got {tuple(W.shape)}")
            if W.size(0) == 1 and B != 1:
                W = W.expand(B, W.size(1), Nx, Nx)
            if W.size(0) != B:
                raise ValueError(f"expected Wb batch {B}, got {W.size(0)}")
            if W.size(1) == 1:
                return W[:, 0]
            if out_dim is not None:
                return W[:, int(out_dim)]
            return W[:, 0]
        raise ValueError(f"weighted trace matrix must have rank 2, 3 or 4, got {W.ndim}")

    def hessian_directional_derivative_from_cache(self, cache, Q, out_dim=None):
        """
        Input-gradient of ``<Q_b, ∂²f/∂x²>`` for each batch row.

        This is the third-derivative contraction used by the Lagrangian and
        stacking adaptors.  ``Q`` may be ``[Nx,Nx]``, ``[B,Nx,Nx]`` or
        ``[B,1,Nx,Nx]``.  Returns ``[B,1,Nx]`` or ``[B,Nx]`` when
        ``out_dim`` is selected.
        """
        with torch.no_grad():
            alpha = cache['alpha']
            G     = cache['G']
            u     = cache['Sxb']
            Omega = cache['Omega']
            W     = self._coerce_weighted_trace_matrix(cache, Q, out_dim=out_dim)

            q  = torch.einsum('bmn,bsm,bsn->bs', W, u, u) - torch.einsum('bmn,smn->bs', W, Omega)
            M  = W + W.transpose(-1, -2)
            Mu = torch.einsum('bmn,bsn->bsm', M, u)
            r  = torch.einsum('sij,bsj->bsi', Omega, Mu)
            out = torch.einsum('bs,bsi->bi', alpha.unsqueeze(0) * G, r - q.unsqueeze(-1) * u)
            out = out.to(self.dtype).contiguous()
            return out if out_dim is not None else out.unsqueeze(1)

    def weighted_trace_hessians_from_cache(self, cache, Wb, out_dim=None):
        """Contract the input Hessian with ``Wb``; ``Wb=None`` gives the Laplacian."""
        with torch.no_grad():
            alpha = cache['alpha']
            G     = cache['G']
            u     = cache['Sxb']
            Omega = cache['Omega']
            W     = self._coerce_weighted_trace_matrix(cache, Wb, out_dim=out_dim)

            q = torch.einsum('bmn,bsm,bsn->bs', W, u, u) - torch.einsum('bmn,smn->bs', W, Omega)
            out = torch.einsum('s,bs,bs->b', alpha, G, q).to(self.dtype).contiguous()
            return out if out_dim is not None else out.unsqueeze(1)

    def weighted_trace_hessians_hessian_from_cache(self, cache, Wb, out_dim=None):
        """Return ``∇²_x <Wb, ∂²f/∂x²>`` for the cached Gaussian mixture."""
        with torch.no_grad():
            alpha = cache['alpha']
            G     = cache['G']
            u     = cache['Sxb']
            Omega = cache['Omega']
            W     = self._coerce_weighted_trace_matrix(cache, Wb, out_dim=out_dim)

            q  = torch.einsum('bmn,bsm,bsn->bs', W, u, u) - torch.einsum('bmn,smn->bs', W, Omega)
            M  = W + W.transpose(-1, -2)
            Mu = torch.einsum('bmn,bsn->bsm', M, u)
            r  = torch.einsum('sij,bsj->bsi', Omega, Mu)
            C  = torch.einsum('sik,bkl,slj->bsij', Omega, M, Omega)
            Hc = torch.einsum('bsi,bsj->bsij', u, u) - Omega.unsqueeze(0)
            core = C - torch.einsum('bsi,bsj->bsij', u, r) - torch.einsum('bsi,bsj->bsij', r, u) + q.unsqueeze(-1).unsqueeze(-1) * Hc
            out = torch.einsum('bs,bsij->bij', alpha.unsqueeze(0) * G, core).to(self.dtype).contiguous()
            return out if out_dim is not None else out.unsqueeze(1)

    def grad_param_jvp_from_cache(self, cache, v, out_dim=None):
        return self.grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def weighted_trace_hessians_param_jvp_from_cache(self, cache, v, Wb, out_dim=None):
        Hv = self.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)
        W = self._coerce_weighted_trace_matrix(cache, Wb, out_dim=out_dim)
        if Hv.dim() == 4:
            Hv = Hv[:, 0]
        out = (W * Hv).sum(dim=(-2, -1)).to(self.dtype).contiguous()
        return out if out_dim is not None else out.unsqueeze(1)

    @torch.no_grad()
    def add_to_NormEqAccum_a(self, x, y, STS, STy, sample_weights=None):
        """
        Accumulate normal equations for a linear mixture-weight surrogate.

        For ``P_Model`` the trainable ``a`` parameters are softmax logits, so the
        forward model is not linear in them.  This helper nevertheless exposes a
        useful Gaussian-component design matrix ``G_s(x)`` for legacy linear
        refinement hooks; callers that write the result back to logits should
        interpret the solve as a warm-start surrogate, not an exact varpro step.
        """
        segments = torch.arange(self.num_segments, device=x.device, dtype=torch.long)
        y2 = y.to(dtype=x.dtype, device=x.device)
        if y2.ndim == 1:
            y2 = y2.unsqueeze(-1)
        y2 = y2[:, :1]
        cache = self.build_cache((x, y2), segments)
        G = cache['G'].to(dtype=STS.dtype, device=STS.device)              # [B,S]
        B, S = G.shape
        P = STS.size(1)

        if P == S:
            design = G
        else:
            design = G.new_zeros(B, P)
            if P >= S * max(1, int(self.seg_width)):
                cols = torch.arange(S, device=G.device) * max(1, int(self.seg_width))
                design[:, cols] = G
            elif P >= S:
                design[:, :S] = G
            else:
                raise ValueError(f"STS has only {P} columns, but P_Model needs at least {S}")

        D = design.unsqueeze(1)                                            # [B,1,P]
        yy = y2.to(dtype=STS.dtype, device=STS.device)
        if sample_weights is None:
            STS += torch.einsum('bop,boq->opq', D, D)
            STy += torch.einsum('bop,bo->op', D, yy).unsqueeze(-1)
        else:
            w = torch.as_tensor(sample_weights, dtype=STS.dtype, device=STS.device)
            if w.ndim == 1:
                w = w[:, None]
            else:
                w = w.reshape(B, -1)[:, :1]
            STS += torch.einsum('bop,boq,bo->opq', D, D, w)
            STy += torch.einsum('bop,bo,bo->op', D, yy, w).unsqueeze(-1)
