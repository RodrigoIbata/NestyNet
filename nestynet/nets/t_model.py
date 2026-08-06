# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import torch
import torch.nn.functional as F

from .base import Segmented_Base_Model
from .builder import register
from .p_model import P_Model
from .pdf_canonical import PDFCanonicalMixin


@register
class T_Model(PDFCanonicalMixin, Segmented_Base_Model):
    """
    Mixture model using multivariate t-distributions.
    """
    _flag_overrides = dict(K_Hermitian=True, use_WN=True)

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device,
                 seg_width=1, a_piece_decay_factor=0.01, nu_floor=1e-3):
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device,
                         seg_width=seg_width, a_piece_decay_factor=a_piece_decay_factor)
        assert Nout_size == 1
        self.dtype = dtype
        self.eps = torch.finfo(self.dtype).eps

        self.nu_floor = torch.as_tensor(nu_floor, dtype=self.dtype, device=self.device)
        nu0 = torch.as_tensor(10.0, dtype=self.dtype, device=self.device)
        c0  = self._softplus_inverse(nu0 - self.nu_floor)
        for s in range(self.num_segments):
            self.c_pieces_fixed[s].fill_(c0)
        self.commit_fixed_parameters_to_fit_()
        if self.c_size == 0:
            self.register_buffer("nu", torch.full((num_segments,), 10.0, dtype=self.dtype, device=self.device))

    @staticmethod
    def _softplus_inverse(x):
        x = torch.as_tensor(x)
        tiny = torch.finfo(x.dtype).tiny
        threshold = torch.as_tensor(20.0, dtype=x.dtype, device=x.device)
        return torch.where(
            x > threshold,
            x + torch.log1p(-torch.exp(-x)),
            torch.log(torch.expm1(x).clamp_min(tiny)),
        )

    def _canonical_pdf_default_nu(self):
        return 8.0

    def _canonical_pdf_component_from_moments(self, mu, cov, **kwargs):
        dev, dt = mu.device, mu.dtype
        nu = float(kwargs.get("default_nu", None) or self._canonical_pdf_default_nu())
        floor = float(self.nu_floor.detach().cpu())
        if nu <= max(2.0, floor):
            raise ValueError("canonical Student-t nu must be larger than max(2, nu_floor)")
        cov = 0.5 * (cov + cov.T)
        precision = (nu / (nu - 2.0)) * torch.linalg.inv(cov)
        precision = 0.5 * (precision + precision.T) + torch.finfo(dt).eps * torch.eye(self.Nx_size, dtype=dt, device=dev)
        A = torch.linalg.cholesky(precision)
        c = self._softplus_inverse(torch.as_tensor(nu - floor, dtype=dt, device=dev)).reshape(1)
        return {"mu": mu, "A": A, "c": c}

    def _canonical_pdf_evaluate_components(self, x, segments):
        seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        y = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
        return self.build_cache((x, y), seg_t)["G"]

    def _canonical_pdf_set_segment(self, seg_idx, component, *, refresh=True, update_seed=False):
        tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=component["A"].device)
        self.set_segment_parameters(
            int(seg_idx),
            b=component["mu"],
            c=component["c"],
            K=component["A"][tri[0], tri[1]].reshape(1, -1),
            refresh=refresh,
            update_seed=update_seed,
        )


    # -----------------------------------------------------------------------------------
    # Analytic Student-t integration helpers.
    #
    # Along x(t) = x0 + v (t - t0), each component reduces to an exact
    # one-dimensional Student-t CDF difference after completing the square in
    # q(t) = (x(t)-b)^T Ω (x(t)-b).  The CDF is evaluated through the regularized
    # incomplete beta function with a torch-only continued fraction.
    # -----------------------------------------------------------------------------------

    def _gather_t_params_for_segments(self, segments, *, device, dtype):
        seg = segments
        if seg is None:
            seg = getattr(self, "_active_segment_indices", None)
        seg_t = self._normalize_segments(seg, device=self.device)
        alpha, b, A, _, nu, _ = self._gather_params(seg_t)
        alpha = alpha.to(device=device, dtype=dtype)
        b = b.to(device=device, dtype=dtype)
        A = A.to(device=device, dtype=dtype)
        nu = nu.to(device=device, dtype=dtype)
        Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2)).contiguous()
        logdetA = torch.log(A.diagonal(dim1=-2, dim2=-1).abs().clamp_min(torch.finfo(dtype).tiny)).sum(-1)
        return alpha.contiguous(), b.contiguous(), A.contiguous(), Omega, nu.contiguous(), logdetA.contiguous()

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

    @staticmethod
    def _betacf(a, b, x, *, max_iter=200):
        dtype = x.dtype
        tiny = torch.as_tensor(torch.finfo(dtype).tiny ** 0.25, dtype=dtype, device=x.device)
        one = torch.ones_like(x)
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = one.clone()
        d = 1.0 - qab * x / qap
        d = torch.where(d.abs() < tiny, tiny.expand_as(d), d)
        d = 1.0 / d
        h = d.clone()
        for m in range(1, int(max_iter) + 1):
            m_t = torch.as_tensor(float(m), dtype=dtype, device=x.device)
            m2 = 2.0 * m_t
            aa = m_t * (b - m_t) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            d = torch.where(d.abs() < tiny, tiny.expand_as(d), d)
            c = 1.0 + aa / c
            c = torch.where(c.abs() < tiny, tiny.expand_as(c), c)
            d = 1.0 / d
            h = h * d * c

            aa = -(a + m_t) * (qab + m_t) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            d = torch.where(d.abs() < tiny, tiny.expand_as(d), d)
            c = 1.0 + aa / c
            c = torch.where(c.abs() < tiny, tiny.expand_as(c), c)
            d = 1.0 / d
            h = h * d * c
        return h

    @classmethod
    def _regularized_incomplete_beta(cls, x, a, b, *, max_iter=200):
        x, a, b = torch.broadcast_tensors(x, a, b)
        dtype = x.dtype
        eps = torch.as_tensor(torch.finfo(dtype).eps, dtype=dtype, device=x.device)
        tiny = torch.as_tensor(torch.finfo(dtype).tiny, dtype=dtype, device=x.device)
        x0 = x
        xc = x.clamp(min=float(tiny.item()), max=float(1.0 - eps.item()))
        logbt = a * torch.log(xc) + b * torch.log1p(-xc) - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
        use_direct = xc < (a + 1.0) / (a + b + 2.0)
        cf_direct = cls._betacf(a, b, xc, max_iter=max_iter)
        val_direct = torch.exp(logbt) * cf_direct / a
        x_comp = (1.0 - xc).clamp(min=float(tiny.item()), max=float(1.0 - eps.item()))
        cf_comp = cls._betacf(b, a, x_comp, max_iter=max_iter)
        val_comp = 1.0 - torch.exp(logbt) * cf_comp / b
        out = torch.where(use_direct, val_direct, val_comp)
        out = torch.where(x0 <= 0.0, torch.zeros_like(out), out)
        out = torch.where(x0 >= 1.0, torch.ones_like(out), out)
        return out.clamp(0.0, 1.0)

    @classmethod
    def _student_t_cdf_standard(cls, z, nu, *, max_iter=200):
        z, nu = torch.broadcast_tensors(z, nu)
        finite = torch.isfinite(z)
        z_safe = torch.where(finite, z, torch.zeros_like(z))
        x = nu / (nu + z_safe.square())
        ib = cls._regularized_incomplete_beta(x, 0.5 * nu, z.new_tensor(0.5), max_iter=max_iter)
        cdf = torch.where(z_safe >= 0.0, 1.0 - 0.5 * ib, 0.5 * ib)
        cdf = torch.where(torch.isneginf(z), torch.zeros_like(cdf), cdf)
        cdf = torch.where(torch.isposinf(z), torch.ones_like(cdf), cdf)
        return cdf.clamp(0.0, 1.0)

    def _integrate_line_components(self, x0, v, t0, lower, upper, *, segments=None, n_terms=None):
        x0 = x0.reshape(-1, self.Nx_size)
        B, Nx = x0.shape
        alpha, b, _, Omega, nu, logdetA = self._gather_t_params_for_segments(segments, device=x0.device, dtype=x0.dtype)
        S = int(alpha.numel())
        if S == 0:
            return x0.new_zeros(B, 0), alpha

        v = torch.as_tensor(v, device=x0.device, dtype=x0.dtype)
        if v.ndim == 1:
            if v.numel() != Nx:
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            Ov = torch.einsum('sij,j->si', Omega, v)
            a_line = torch.einsum('i,si->s', v, Ov).unsqueeze(0).expand(B, S)
        elif v.ndim == 2:
            if v.shape != (B, Nx):
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            Ov = torch.einsum('sij,bj->bsi', Omega, v)
            a_line = torch.einsum('bi,bsi->bs', v, Ov)
        else:
            raise ValueError("v must have shape (Nx,) or (B,Nx)")

        t0 = self._as_batch_vector(t0, B, device=x0.device, dtype=x0.dtype, name="t0")
        lo = self._as_batch_vector(lower, B, device=x0.device, dtype=x0.dtype, name="lower")
        hi = self._as_batch_vector(upper, B, device=x0.device, dtype=x0.dtype, name="upper")
        dL = (lo - t0).unsqueeze(-1)
        dU = (hi - t0).unsqueeze(-1)
        width = (hi - lo).unsqueeze(-1)

        xb = x0[:, None, :] - b[None, :, :]
        Sxb = torch.einsum('sij,bsj->bsi', Omega, xb)
        q0 = (xb * Sxb).sum(dim=-1)
        if v.ndim == 1:
            beta_line = (xb * Ov.unsqueeze(0)).sum(dim=-1)
        else:
            beta_line = (xb * Ov).sum(dim=-1)

        eps = torch.finfo(x0.dtype).tiny ** 0.5
        moving = a_line.abs() > eps
        a_safe = torch.where(moving, a_line.abs(), torch.ones_like(a_line))
        shift = beta_line / a_safe
        c_perp = (q0 - beta_line * shift).clamp_min(0.0)
        m = (nu.view(1, S) + c_perp).clamp_min(torch.finfo(x0.dtype).tiny)
        beta = 0.5 * (nu + Nx)
        df_line = (nu + Nx - 1.0).view(1, S)
        zL = (dL + shift) * torch.sqrt(a_safe * df_line / m)
        zU = (dU + shift) * torch.sqrt(a_safe * df_line / m)
        max_iter = 200 if n_terms is None else int(n_terms)
        cdf_diff = self._student_t_cdf_standard(zU, df_line, max_iter=max_iter) - self._student_t_cdf_standard(zL, df_line, max_iter=max_iter)

        pi = torch.as_tensor(math.pi, dtype=x0.dtype, device=x0.device)
        log_pref = (
            logdetA.view(1, S)
            + torch.lgamma(0.5 * (nu + Nx - 1.0)).view(1, S)
            - torch.lgamma(0.5 * nu).view(1, S)
            - 0.5 * Nx * (torch.log(nu).view(1, S) + torch.log(pi))
            + 0.5 * (torch.log(pi) + torch.log(m) - torch.log(a_safe))
            + beta.view(1, S) * (torch.log(nu).view(1, S) - torch.log(m))
        )
        I_move = torch.exp(log_pref) * cdf_diff

        logC = (
            logdetA
            + torch.lgamma(beta)
            - torch.lgamma(0.5 * nu)
            - 0.5 * Nx * (torch.log(nu) + torch.log(pi))
        )
        G0 = torch.exp(logC.view(1, S) - beta.view(1, S) * torch.log1p(q0 / nu.view(1, S)))
        I_flat = G0 * width
        I_comp = torch.where(moving, I_move, I_flat)
        return I_comp.contiguous(), alpha

    def integrate_dim(self, x: torch.Tensor, dim: int, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None):
        x_flat = x.reshape(-1, self.Nx_size)
        B, Nx = x_flat.shape
        dim = int(dim)
        if not (0 <= dim < Nx):
            raise ValueError(f"dim must be in [0,{Nx-1}]")
        v = torch.zeros(Nx, dtype=x_flat.dtype, device=x_flat.device)
        v[dim] = 1.0
        I_comp, alpha = self._integrate_line_components(x_flat, v, x_flat[:, dim], lower, upper, segments=segments, n_terms=n_terms)
        I = torch.einsum('s,bs->b', alpha, I_comp).unsqueeze(-1)
        if out_dim is not None:
            if int(out_dim) != 0:
                raise ValueError("T_Model has only out_dim=0")
            return I[:, 0]
        return I.to(self.dtype).contiguous()

    def integrate_line(self, x0: torch.Tensor, v: torch.Tensor, t0, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None, arclength: bool = False):
        x0 = x0.reshape(-1, self.Nx_size)
        B, Nx = x0.shape
        I_comp, alpha = self._integrate_line_components(x0, v, t0, lower, upper, segments=segments, n_terms=n_terms)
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
                raise ValueError("T_Model has only out_dim=0")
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

    def _segment_scale_matrices(self, segments=None):
        if segments is None:
            segments = torch.arange(self.num_segments, device=self.device, dtype=torch.long)
        alpha, b, A, _, nu, _ = self._gather_params(segments)
        eye = torch.eye(self.Nx_size, dtype=self.dtype, device=self.device).expand(A.shape[0], self.Nx_size, self.Nx_size)
        A_inv = torch.linalg.solve_triangular(A, eye, upper=False)
        sigma = torch.einsum("ski,skj->sij", A_inv, A_inv)
        return alpha, b, A, sigma, nu

    def _set_t_mixture_from_components(self, weights, centers, scale_matrices, nu):
        weights = weights.to(device=self.device, dtype=self.dtype).reshape(-1)
        centers = centers.to(device=self.device, dtype=self.dtype)
        scale_matrices = scale_matrices.to(device=self.device, dtype=self.dtype)
        nu = nu.to(device=self.device, dtype=self.dtype).reshape(-1)
        if int(weights.numel()) != self.num_segments:
            raise ValueError("weights length must match num_segments")
        if centers.shape != (self.num_segments, self.Nx_size):
            raise ValueError("centers shape must be (num_segments, Nx_size)")
        if scale_matrices.shape != (self.num_segments, self.Nx_size, self.Nx_size):
            raise ValueError("scale_matrices shape must be (num_segments, Nx_size, Nx_size)")

        weights = weights.clamp_min(torch.finfo(self.dtype).tiny)
        weights = weights / weights.sum()
        logits = torch.log(weights)
        logits = logits - logits.mean()
        tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=self.device)
        floor = self.nu_floor.to(device=self.device, dtype=self.dtype)
        for s in range(self.num_segments):
            precision = torch.linalg.inv(0.5 * (scale_matrices[s] + scale_matrices[s].T))
            precision = 0.5 * (precision + precision.T)
            A = torch.linalg.cholesky(precision)
            c = self._softplus_inverse((nu[s] - floor).clamp_min(torch.finfo(self.dtype).eps)).reshape(1)
            self.set_segment_parameters(
                s,
                a=logits[s : s + 1],
                b=centers[s],
                c=c,
                K=A[tri[0], tri[1]].reshape(1, -1),
                refresh=False,
                update_seed=True,
            )
        self.commit_fixed_parameters_to_fit_()

    def _student_t_logpdf(self, x, mean, scale, nu):
        d = int(mean.numel())
        xc = x.reshape(-1, d) - mean.reshape(1, d)
        precision = torch.linalg.inv(0.5 * (scale + scale.T))
        q = torch.einsum("bi,ij,bj->b", xc, precision, xc)
        sign, logdet = torch.linalg.slogdet(scale)
        if float(sign.item()) <= 0.0:
            raise ValueError("Student-t scale matrix must be positive definite")
        nu_t = torch.as_tensor(nu, dtype=x.dtype, device=x.device)
        return (
            torch.lgamma(0.5 * (nu_t + d))
            - torch.lgamma(0.5 * nu_t)
            - 0.5 * d * (torch.log(nu_t) + math.log(math.pi))
            - 0.5 * logdet
            - 0.5 * (nu_t + d) * torch.log1p(q / nu_t)
        )

    def _generalized_laguerre_gamma_rule(self, shape, n_quad, *, dtype, device):
        alpha = torch.as_tensor(float(shape) - 1.0, dtype=dtype, device=device)
        if float(alpha.item()) <= -1.0:
            raise ValueError("generalized Laguerre shape must be positive")
        n = int(n_quad)
        i = torch.arange(n, dtype=dtype, device=device)
        diag = 2.0 * i + alpha + 1.0
        if n > 1:
            k = torch.arange(1, n, dtype=dtype, device=device)
            off = torch.sqrt(k * (k + alpha))
            jac = torch.diag(diag) + torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
        else:
            jac = torch.diag(diag)
        nodes, vecs = torch.linalg.eigh(jac)
        raw_weights = torch.exp(torch.lgamma(alpha + 1.0)) * vecs[0, :].square()
        gamma_weights = raw_weights / torch.exp(torch.lgamma(alpha + 1.0))
        return nodes, gamma_weights

    @torch.no_grad()
    def project_linear(self, L, offset=None):
        """Return the exact linear projection as another T_Model.

        If x follows this mixture and y = L x + offset, each component remains
        Student-t with the same degrees of freedom and projected scale matrix.
        """
        L = torch.as_tensor(L, dtype=self.dtype, device=self.device)
        if L.ndim == 1:
            L = L.reshape(1, -1)
        if L.shape[1] != self.Nx_size:
            raise ValueError("L must have shape (Ny, Nx_size)")
        out_dim = int(L.shape[0])
        if offset is None:
            offset_t = torch.zeros(out_dim, dtype=self.dtype, device=self.device)
        else:
            offset_t = torch.as_tensor(offset, dtype=self.dtype, device=self.device).reshape(out_dim)

        alpha, b, _, sigma, nu = self._segment_scale_matrices()
        centers = b @ L.T + offset_t.reshape(1, -1)
        projected_sigma = torch.einsum("ai,sij,bj->sab", L, sigma, L)
        projected = self.__class__(
            1,
            out_dim,
            self.num_segments,
            self.model_scale,
            self.dtype,
            self.device,
            seg_width=1,
            nu_floor=float(self.nu_floor.detach().cpu()),
        )
        projected._set_t_mixture_from_components(alpha, centers, projected_sigma, nu)
        return projected

    @torch.no_grad()
    def condition_linear(self, L_obs, y_obs, L_query, offset_obs=None, offset_query=None, prune_tol=0.0):
        """Condition the mixture on exact linear observables.

        Returns a T_Model for q = L_query x + offset_query conditional on
        o = L_obs x + offset_obs = y_obs.
        """
        L_obs = torch.as_tensor(L_obs, dtype=self.dtype, device=self.device)
        L_query = torch.as_tensor(L_query, dtype=self.dtype, device=self.device)
        if L_obs.ndim == 1:
            L_obs = L_obs.reshape(1, -1)
        if L_query.ndim == 1:
            L_query = L_query.reshape(1, -1)
        if L_obs.shape[1] != self.Nx_size or L_query.shape[1] != self.Nx_size:
            raise ValueError("L_obs and L_query must have Nx_size columns")
        d_obs = int(L_obs.shape[0])
        d_query = int(L_query.shape[0])
        y_obs = torch.as_tensor(y_obs, dtype=self.dtype, device=self.device).reshape(d_obs)
        off_obs = torch.zeros(d_obs, dtype=self.dtype, device=self.device) if offset_obs is None else torch.as_tensor(offset_obs, dtype=self.dtype, device=self.device).reshape(d_obs)
        off_query = torch.zeros(d_query, dtype=self.dtype, device=self.device) if offset_query is None else torch.as_tensor(offset_query, dtype=self.dtype, device=self.device).reshape(d_query)

        alpha, b, _, sigma, nu = self._segment_scale_matrices()
        centers = []
        scales = []
        cond_nu = []
        log_weights = []
        for s in range(self.num_segments):
            mean_o = L_obs @ b[s] + off_obs
            mean_q = L_query @ b[s] + off_query
            sigma_oo = L_obs @ sigma[s] @ L_obs.T
            sigma_qo = L_query @ sigma[s] @ L_obs.T
            sigma_oq = sigma_qo.T
            sigma_qq = L_query @ sigma[s] @ L_query.T
            solve_oo = torch.linalg.solve(sigma_oo, (y_obs - mean_o).reshape(-1, 1)).reshape(-1)
            delta = torch.dot(y_obs - mean_o, solve_oo)
            gain = torch.linalg.solve(sigma_oo, sigma_oq).T
            center = mean_q + gain @ (y_obs - mean_o)
            schur = sigma_qq - gain @ sigma_oq
            scale = ((nu[s] + delta) / (nu[s] + d_obs)) * (0.5 * (schur + schur.T))
            centers.append(center)
            scales.append(scale)
            cond_nu.append(nu[s] + d_obs)
            log_weights.append(torch.log(alpha[s].clamp_min(torch.finfo(self.dtype).tiny)) + self._student_t_logpdf(y_obs, mean_o, sigma_oo, nu[s])[0])

        log_weights = torch.stack(log_weights)
        weights = torch.softmax(log_weights, dim=0)
        keep = weights > float(prune_tol)
        if not bool(keep.any()):
            keep[torch.argmax(weights)] = True
        weights = weights[keep]
        weights = weights / weights.sum()
        centers_t = torch.stack(centers).index_select(0, torch.nonzero(keep, as_tuple=False).flatten())
        scales_t = torch.stack(scales).index_select(0, torch.nonzero(keep, as_tuple=False).flatten())
        nu_t = torch.stack(cond_nu).index_select(0, torch.nonzero(keep, as_tuple=False).flatten())
        conditioned = self.__class__(
            1,
            d_query,
            int(weights.numel()),
            self.model_scale,
            self.dtype,
            self.device,
            seg_width=1,
            nu_floor=float(self.nu_floor.detach().cpu()),
        )
        conditioned._set_t_mixture_from_components(weights, centers_t, scales_t, nu_t)
        return conditioned

    @torch.no_grad()
    def to_gaussian_scale_mixture(self, n_quad=16, prune_tol=1.0e-12, *, return_metadata=False):
        """Approximate this T_Model as a P_Model using Gamma/Laguerre quadrature."""
        alpha, b, A, _, nu = self._segment_scale_matrices()
        weights = []
        centers = []
        factors = []
        source_segments = []
        lambdas = []
        for s in range(self.num_segments):
            shape = 0.5 * float(nu[s].detach().cpu())
            nodes, gamma_weights = self._generalized_laguerre_gamma_rule(
                shape,
                int(n_quad),
                dtype=self.dtype,
                device=self.device,
            )
            lambda_nodes = 2.0 * nodes / nu[s]
            for j in range(int(n_quad)):
                weight = alpha[s] * gamma_weights[j]
                if float(weight.detach().cpu()) <= float(prune_tol):
                    continue
                weights.append(weight)
                centers.append(b[s])
                factors.append(torch.sqrt(lambda_nodes[j]) * A[s])
                source_segments.append(int(s))
                lambdas.append(float(lambda_nodes[j].detach().cpu()))
        if not weights:
            s = int(torch.argmax(alpha).detach().cpu())
            weights = [torch.ones((), dtype=self.dtype, device=self.device)]
            centers = [b[s]]
            factors = [A[s]]
            source_segments = [s]
            lambdas = [1.0]

        weights_t = torch.stack(weights)
        weights_t = weights_t / weights_t.sum()
        centers_t = torch.stack(centers)
        factors_t = torch.stack(factors)
        model = P_Model(
            1,
            self.Nx_size,
            int(weights_t.numel()),
            self.model_scale,
            self.dtype,
            self.device,
            seg_width=1,
        )
        logits = torch.log(weights_t.clamp_min(torch.finfo(self.dtype).tiny))
        logits = logits - logits.mean()
        tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=self.device)
        for s in range(model.num_segments):
            model.set_segment_parameters(
                s,
                a=logits[s : s + 1],
                b=centers_t[s],
                K=factors_t[s][tri[0], tri[1]].reshape(1, -1),
                refresh=False,
                update_seed=True,
            )
        model.commit_fixed_parameters_to_fit_()
        if return_metadata:
            return model, {
                "n_quad": int(n_quad),
                "source_segments": source_segments,
                "lambda": lambdas,
                "weights": [float(w.detach().cpu()) for w in weights_t],
            }
        return model

    @torch.no_grad()
    def anneal_nu(self, target_nu, preserve="core", *, update_seed=True):
        """Move component ν values while rescaling A by a chosen invariant.

        preserve="scale" keeps the Student-t scale matrix Sigma fixed.
        preserve="covariance" keeps nu/(nu-2) * Sigma fixed.
        preserve="core" keeps the quadratic curvature at the component mode fixed.
        """
        target = torch.as_tensor(target_nu, dtype=self.dtype, device=self.device)
        if target.ndim == 0:
            target = target.expand(self.num_segments)
        target = target.reshape(-1)
        if int(target.numel()) != self.num_segments:
            raise ValueError("target_nu must be scalar or have length num_segments")
        if bool(torch.any(target <= self.nu_floor)):
            raise ValueError("target_nu must be larger than nu_floor")

        alpha, b, A, _, old_nu = self._segment_scale_matrices()
        tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=self.device)
        logits = torch.log(alpha.clamp_min(torch.finfo(self.dtype).tiny))
        logits = logits - logits.mean()
        for s in range(self.num_segments):
            if preserve == "scale":
                omega_scale = torch.ones((), dtype=self.dtype, device=self.device)
            elif preserve == "covariance":
                if float(old_nu[s].detach().cpu()) <= 2.0 or float(target[s].detach().cpu()) <= 2.0:
                    raise ValueError("covariance preservation requires old and target nu > 2")
                omega_scale = (target[s] / (target[s] - 2.0)) * ((old_nu[s] - 2.0) / old_nu[s])
            elif preserve == "core":
                dim = float(self.Nx_size)
                omega_scale = ((old_nu[s] + dim) / old_nu[s]) * (target[s] / (target[s] + dim))
            else:
                raise ValueError("preserve must be one of 'scale', 'covariance', or 'core'")
            new_A = torch.sqrt(omega_scale) * A[s]
            c = torch.log(torch.expm1((target[s] - self.nu_floor).clamp_min(torch.finfo(self.dtype).eps))).reshape(1)
            self.set_segment_parameters(
                s,
                a=logits[s : s + 1],
                b=b[s],
                c=c,
                K=new_A[tri[0], tri[1]].reshape(1, -1),
                refresh=False,
                update_seed=update_seed,
            )
        self.commit_fixed_parameters_to_fit_()
        return self

    def build_cache(self, data, segments):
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
        seg_t = torch.as_tensor(segments, device=device, dtype=torch.long)
        S = seg_t.numel()
        Lt = (Nx * (Nx + 1)) // 2
        tri = torch.tril_indices(Nx, Nx, 0, device=device)

        alpha, b, A, _, nu, dnudc = self._gather_params(seg_t)
        Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2))
        xb = x[:, None, :] - b[None, :, :]
        Sxb = torch.einsum('sij,bsj->bsi', Omega, xb)
        q = (xb * Sxb).sum(-1)
        log_r = torch.log1p(q / nu[None, :])
        beta = 0.5 * (nu + Nx)

        logdetA = torch.log(A.diagonal(dim1=-2, dim2=-1).abs() + torch.finfo(dtype).eps).sum(-1)
        logC = logdetA + torch.lgamma(beta) - torch.lgamma(0.5 * nu) - 0.5 * Nx * (torch.log(nu) + math.log(math.pi))
        Q = torch.exp(log_r)                                    # Q = 1 + q/nu  (numerically stable via exp(log1p))
        G = torch.exp(logC[None, :] - beta[None, :] * log_r)
        f = torch.einsum('s,bs->b', alpha, G).unsqueeze(-1).contiguous()

        eye = torch.eye(Nx, dtype=dtype, device=device).expand(S, Nx, Nx)
        A_inv = torch.linalg.solve_triangular(A, eye, upper=False)
        A_inv_T = A_inv.transpose(-1, -2).contiguous()

        cache = {
            'SegmentedModel': True,
            'Nx': Nx,
            'S': S,
            'Lt': Lt,
            'Pseg': (2 + Nx + Lt),
            'O': 1, 'tri': tri,
            'x': x.contiguous(),
            'y': y.contiguous(),
            'alpha': alpha,
            'b': b,
            'A': A.contiguous(),
            'A_inv_T': A_inv_T,
            'Omega': Omega.contiguous(),
            'nu': nu,
            'dnudc': dnudc,
            'beta': beta,
            'xb': xb.contiguous(),
            'Sxb': Sxb.contiguous(),
            'q': q.contiguous(),
            'r': q.contiguous(),
            'log_r': log_r.contiguous(),
            'Q': Q.contiguous(),
            'G': G.contiguous(),
            'f': f
        }

        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=device, dtype=dtype)
            if sig.ndim == 0: sig = sig.expand(B, 1)
            elif sig.ndim == 1: sig = sig.unsqueeze(-1)
            elif sig.ndim >= 3: sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))
            eps = torch.finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache['target_sigma']   = sig.contiguous()
            cache['sample_weights'] = (1.0 / (sig * sig)).contiguous()

        return cache

    def _gather_params(self, segments):
        """
        Gather per-segment parameters for the given segment indices.

        Input
        -----
        segments : 1D LongTensor-like of indices (S_sel,)

        Returns
        -------
        alpha : (S_sel,)           # mixture weights for selected segments
        b     : (S_sel, Nx)        # means
        A     : (S_sel, Nx, Nx)    # lower-triangular factor built from packed K
        tri   : (2, Lt)            # lower-tri index buffer (row idx, col idx)
        nu    : (S_sel,)           # degrees of freedom
        dnudc : (S_sel,)           # d(nu)/d(c) = sigmoid(c); zeros if c is absent
        """
        device = self.device
        dtype  = self.dtype
        Nx     = self.Nx_size

        # ── normalize segment indices ─────────────────────────────────────────
        seg_t  = torch.as_tensor(segments, device=device, dtype=torch.long)
        S_sel  = int(seg_t.numel())

        # ── raw parameter pieces from the base class ──────────────────────────
        a_p, b_p, c_p, K_p = self.get_parameters()   # lists of per-segment tensors

        # ── mixture weights α from logits over ALL segments ───────────────────
        # If 'a' is absent, use zeros → uniform softmax.
        if a_p:
            # expected each ap is scalar-like; stack → (1, S_all)
            a_logits_all = torch.stack([ap.reshape(-1) for ap in a_p], dim=-1)
        else:
            a_logits_all = torch.zeros(1, self.num_segments, dtype=dtype, device=device)

        alpha_all = torch.softmax(a_logits_all, dim=-1).squeeze(0)      # (S_all,)
        alpha     = alpha_all.index_select(0, seg_t).contiguous()        # (S_sel,)

        # ── means b ───────────────────────────────────────────────────────────
        # each bp is (Nx,) → stack → (S_all, Nx)
        b_all = torch.stack([bp.reshape(-1) for bp in b_p], dim=0)
        b_sel = b_all.index_select(0, seg_t).contiguous()                # (S_sel, Nx)

        # ── packed K → lower-tri A ────────────────────────────────────────────
        # each kp is (Lt,) → stack → (S_all, Lt)
        K_all = torch.stack([kp.reshape(-1) for kp in K_p], dim=0)       # (S_all, Lt)
        tri   = torch.tril_indices(Nx, Nx, 0, device=device)            # (2, Lt)
        A     = torch.zeros(S_sel, Nx, Nx, dtype=dtype, device=device)   # (S_sel,Nx,Nx)
        A[:, tri[0], tri[1]] = K_all.index_select(0, seg_t)              # fill lower-tri
        A = A.contiguous()

        # ── ν and derivative dν/dc ───────────────────────────────────────────
        if self.c_size > 0:
            # each cp is scalar-like → stack → (S_all, 1) → select → (S_sel,)
            c_all = torch.stack([cp.reshape(-1) for cp in c_p], dim=0)
            c_sel = c_all.index_select(0, seg_t).squeeze(-1)             # (S_sel,)
            # ν = ν_floor + softplus(c)  ⇒ dν/dc = sigmoid(c)
            nu    = (self.nu_floor + F.softplus(c_sel)).contiguous()     # (S_sel,)
            dnudc = torch.sigmoid(c_sel).contiguous()                    # (S_sel,)
        else:
            # fixed-ν path stored as a buffer self.nu: (S_all,)
            nu    = self.nu.index_select(0, seg_t).contiguous()          # (S_sel,)
            dnudc = torch.zeros_like(nu)                                 # (S_sel,)

        return alpha, b_sel, A, tri, nu, dnudc

    def forward(self, x):
        """
        Student‑t mixture scalar output f(x).

        Shapes
        -------
        x        : (B, Nx)
        alpha    : (S,)
        b        : (S, Nx)
        A        : (S, Nx, Nx)  lower-triangular
        nu       : (S,)
        return   : (B, 1)
        """
        # ──  segments / parameters ────────────────────────────────────────────
        seg_idx = torch.arange(self.num_segments, device=self.device)
        alpha, b, A, _, nu, _ = self._gather_params(seg_idx)            # see shapes above
        B, Nx = x.shape
        nu_   = nu.view(1, -1)                                          # (1,S)

        # ──  geometry & quadratic form q = (x-b)^T Ω (x-b) ───────────────────
        xb   = x[:, None, :] - b[None, :, :]                             # (B,S,Nx), y := x-b
        # Ω = A A^T (use einsum for explicitness and stability)
        Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2))     # (S,Nx,Nx)
        Sxb   = torch.einsum('sij,bsj->bsi', Omega, xb)                  # (B,S,Nx) = Ω y
        q     = (xb * Sxb).sum(-1)                                       # (B,S)

        # ──  t‑kernel pieces ─────────────────────────────────────────────────
        log_r  = torch.log1p(q / nu_)                                    # (B,S),  log(1 + q/nu)
        beta   = 0.5 * (nu + Nx)                                         # (S,)
        logdetA = torch.log(A.diagonal(dim1=-2, dim2=-1).abs() + self.eps).sum(-1)  # (S,)
        logC    = (
            logdetA
            + torch.lgamma(beta)
            - torch.lgamma(0.5 * nu)
            - 0.5 * Nx * (torch.log(nu) + math.log(math.pi))
        )                                                                # (S,)
        T_part = torch.exp(logC.view(1, -1) - beta.view(1, -1) * log_r)  # (B,S)

        # ──  assemble mixture ────────────────────────────────────────────────
        f = torch.einsum('s,bs->b', alpha, T_part)                       # (B,)
        return f.unsqueeze(-1)                                           # (B,1)

    # ------------------------------------------------------------------
    # Derivatives methods:
    # ------------------------------------------------------------------

    # First derivative wrt inputs: ∂f/∂x  [B,O,Nx]
    def grad(self, x):
        """
        Analytic gradient ∇_x f(x) for Student‑t mixture.

        Shapes
        -------
        x        : (B, Nx)
        return   : (B, 1, Nx)
        """
        with torch.no_grad():
            # ──  segments / parameters ───────────────────────────────────────
            seg_idx = torch.arange(self.num_segments, device=self.device)
            alpha, b, A, _, nu, _ = self._gather_params(seg_idx)
            B, Nx = x.shape
            nu_   = nu.view(1, -1)                                       # (1,S)

            # ──  geometry & q ───────────────────────────────────────────────
            xb    = x[:, None, :] - b[None, :, :]                        # (B,S,Nx)
            Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2)) # (S,Nx,Nx)
            Sxb   = torch.einsum('sij,bsj->bsi', Omega, xb)              # (B,S,Nx)
            q     = (xb * Sxb).sum(-1)                                   # (B,S)

            # ──  t‑kernel pieces ────────────────────────────────────────────
            log_r  = torch.log1p(q / nu_)                                # (B,S)
            beta   = 0.5 * (nu + Nx)                                     # (S,)
            logdetA = torch.log(A.diagonal(dim1=-2, dim2=-1).abs() + self.eps).sum(-1)  # (S,)
            logC    = (
                logdetA
                + torch.lgamma(beta)
                - torch.lgamma(0.5 * nu)
                - 0.5 * Nx * (torch.log(nu) + math.log(math.pi))
            )                                                            # (S,)
            T_part = torch.exp(logC.view(1, -1) - beta.view(1, -1) * log_r)  # (B,S)

            # λ = (ν+Nx)/(ν+q)
            lam = (nu_ + Nx) / (nu_ + q)                                 # (B,S)

            # ──  assemble gradient:  ∇_x f = -Σ_s α_s T_s λ_s Ω_s (x-b) ─────
            w = alpha.view(1, -1) * T_part * lam                         # (B,S)
            g = -torch.einsum('bs,bsn->bn', w, Sxb)                      # (B,Nx)
            return g.unsqueeze(1)                                        # (B,1,Nx)

    # Second derivative wrt inputs (input Hessian): ∂²f/∂x²  [B,O,Nx,Nx]
    def grad_grad(self, x):
        """
        Analytic Hessian H_x f(x) for Student‑t mixture.

        Shapes
        -------
        x        : (B, Nx)
        return   : (B, 1, Nx, Nx)
        """
        with torch.no_grad():
            # ──  segments / parameters ───────────────────────────────────────
            seg_idx = torch.arange(self.num_segments, device=self.device)
            alpha, b, A, _, nu, _ = self._gather_params(seg_idx)
            B, Nx = x.shape
            nu_   = nu.view(1, -1)                                       # (1,S)

            # ──  geometry & q ───────────────────────────────────────────────
            Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2)) # (S,Nx,Nx)
            xb    = x[:, None, :] - b[None, :, :]                        # (B,S,Nx)
            Sxb   = torch.einsum('sij,bsj->bsi', Omega, xb)              # (B,S,Nx)
            q     = (xb * Sxb).sum(-1)                                   # (B,S)

            # ──  t‑kernel pieces ────────────────────────────────────────────
            log_r  = torch.log1p(q / nu_)                                # (B,S)
            beta   = 0.5 * (nu + Nx)                                     # (S,)
            logdetA = torch.log(A.diagonal(dim1=-2, dim2=-1).abs() + self.eps).sum(-1)  # (S,)
            logC    = (
                logdetA
                + torch.lgamma(beta)
                - torch.lgamma(0.5 * nu)
                - 0.5 * Nx * (torch.log(nu) + math.log(math.pi))
            )                                                            # (S,)
            T_part = torch.exp(logC.view(1, -1) - beta.view(1, -1) * log_r)  # (B,S)

            # λ and χ:
            #   λ = (ν+Nx)/(ν+q)
            #   lam*χ = lam*lam + 2*lam/(ν+q)  (rank‑1 weight for Sxb ⊗ Sxb)
            lam    = (nu_ + Nx) / (nu_ + q)                              # (B,S)
            inv_nuq= 1.0 / (nu_ + q)                                     # (B,S)
            chi    = lam + 2.0 * inv_nuq                                 # (B,S)

            # weights
            w_rank = alpha.view(1, -1) * T_part * lam * chi              # (B,S)
            w_iso  = alpha.view(1, -1) * T_part * lam                    # (B,S)

            # ──  assemble Hessian:  H = Σ_s [ w_rank·(Ωy)(Ωy)^T  -  w_iso·Ω ] ───
            H_rank1 = torch.einsum('bs,bsn,bsm->bnm', w_rank, Sxb, Sxb)  # (B,Nx,Nx)
            H_iso   = torch.einsum('sij,bs->bij', Omega, w_iso)          # (B,Nx,Nx)

            # enforce symmetry explicitly (cheap and safe)
            H = H_rank1 - H_iso
            H = 0.5 * (H + H.transpose(-1, -2))                          # (B,Nx,Nx)

            return H.unsqueeze(1)                                        # (B,1,Nx,Nx)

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

            # --- global softmax over all segments, then gather active ones -----------
            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()
            a_logits_all = (torch.stack([ap.view(-1) for ap in a_pieces], dim=-1)
                            if a_pieces else torch.zeros(1, self.num_segments, dtype=self.dtype, device=self.device))
            alpha_all = torch.softmax(a_logits_all, dim=-1).squeeze(0)                 # [S_tot]
            alpha = alpha_all.index_select(0, seg_t)                                    # [S]

            # --- K → A, Ω; lower-tri packing ----------------------------------------
            (Nx * (Nx + 1)) // 2
            tri = torch.tril_indices(Nx, Nx, 0, device=self.device)
            K_all = torch.stack([kp.view(-1) for kp in K_pieces], dim=0)                # [S_tot, Lt]
            K_sel = K_all.index_select(0, seg_t)                                        # [S, Lt]
            A = torch.zeros(len(seg_t), Nx, Nx, dtype=self.dtype, device=self.device)
            A[:, tri[0], tri[1]] = K_sel
            AT = A.transpose(-1, -2)
            Omega = torch.einsum('sik,skj->sij', A, AT)                                 # [S, Nx, Nx]
            diagA = A.diagonal(dim1=-2, dim2=-1).abs().prod(dim=-1)                     # [S]

            # --- b and (optionally) c → ν -------------------------------------------
            b_all = torch.stack([bp.view(-1) for bp in b_pieces], dim=0)                # [S_tot, Nx]
            b_sel = b_all.index_select(0, seg_t)                                        # [S, Nx]

            if self.c_size > 0:
                c_all = torch.stack([cp.view(-1) for cp in c_pieces], dim=0).squeeze(-1)  # [S_tot]
                c_sel = c_all.index_select(0, seg_t)                                       # [S]
                nu    = self.nu_floor + torch.nn.functional.softplus(c_sel)                # [S]
                dnudc = torch.sigmoid(c_sel)                                               # [S]
            else:
                nu    = self.nu.index_select(0, seg_t)                                     # [S]
                dnudc = None

            # --- forward pieces ------------------------------------------------------
            xb   = x[:, None, :] - b_sel[None, :, :]                                     # [B, S, Nx]
            Sxb  = torch.einsum('sij,bsj->bsi', Omega, xb)                               # [B, S, Nx]
            q    = (xb * Sxb).sum(-1)                                                    # [B, S]
            logQ = torch.log1p(q / nu[None, :])                                          # [B, S]
            beta = 0.5 * (nu + Nx)                                                       # [S]
            logC = (torch.lgamma(beta) - torch.lgamma(0.5 * nu)
                    - 0.5 * Nx * (torch.log(nu) + math.log(math.pi)))                    # [S]
            G_part = (diagA[None, :] * torch.exp(logC)[None, :]) * torch.exp(-beta[None, :] * logQ)  # [B, S]
            sum_f  = torch.einsum('s,bs->b', alpha, G_part)                              # [B]

            # --- parameter partials --------------------------------------------------
            # a: α (G - f)
            dG_da = (alpha * (G_part - sum_f[:, None]))                                  # [B, S]

            # b: α G λ Ω (x - b)
            lam   = (nu[None, :] + Nx) / (nu[None, :] + q)                               # [B, S]
            dG_db = (alpha[None, :] * G_part * lam).unsqueeze(-1) * Sxb                  # [B, S, Nx]

            # K (via A): α G [ A^{-T} - λ (x-b)(x-b)^T A ]
            I = torch.eye(Nx, dtype=self.dtype, device=self.device).expand_as(A)
            A_inv = torch.linalg.solve_triangular(A, I, upper=False)                     # [S, Nx, Nx]
            A_inv_T = A_inv.transpose(-1, -2).contiguous()
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                                   # [B, S, Nx, Nx]
            Tmat  = A_inv_T.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum('bsij,sjk->bsik', outer, A)                              # [B, S, Nx, Nx]
            dG_dK = (alpha[None, :] * G_part).view(B, -1, 1, 1) * Tmat                   # [B, S, Nx, Nx]
            dG_dK = dG_dK[:, :, tri[0], tri[1]]                                          # [B, S, Lt]

            # c (ν): α G (∂logT/∂ν) (∂ν/∂c)
            if self.c_size > 0:
                psi1 = torch.special.digamma(0.5 * (nu + Nx))                            # [S]
                psi0 = torch.special.digamma(0.5 * nu)                                   # [S]
                dlogT_dnu = (0.5 * (psi1 - psi0)) - (Nx / (2.0 * nu))                    # [S]
                dlogT_dnu = dlogT_dnu[None, :] - 0.5 * logQ + \
                            (beta[None, :] * q) / (nu[None, :] * (nu[None, :] + q))     # [B, S]
                dG_dc = (alpha[None, :] * G_part) * dlogT_dnu * dnudc[None, :]           # [B, S]
            # -------------------------------------------------------------------------

            # --- pack to OSTP: (B,1,*,S) then flatten to (B,1,S*Pseg) ----------------
            dA = dG_da.unsqueeze(1).unsqueeze(1)                                         # [B,1,1,S]
            dB = dG_db.permute(0, 2, 1).unsqueeze(1)                                     # [B,1,Nx,S]
            dK = dG_dK.permute(0, 2, 1).unsqueeze(1)                                     # [B,1,Lt,S]

            if self.c_size > 0:
                dC = dG_dc.unsqueeze(1).unsqueeze(1)                                     # [B,1,1,S]
                dG_block = torch.cat([dA, dB, dC, dK], dim=2)                            # [B,1,2+Nx+Lt,S]
            else:
                dG_block = torch.cat([dA, dB, dK], dim=2)                                # [B,1,1+Nx+Lt,S]

            J = dG_block.permute(0, 1, 3, 2).contiguous().view(B, self.Nout_size, -1)    # [B,1,S*Pseg]
            return J

    # Param-Jacobian J_{f,θ} from cache (f‑semantics), packed OSTP  [B,O,P] or [B,P]
    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
        tri = cache['tri']
        alpha, nu, beta = cache['alpha'], cache['nu'], cache['beta']
        A, A_inv_T, _Omega = cache['A'], cache['A_inv_T'], cache['Omega']
        xb, Sxb, q, log_r, G = cache['xb'], cache['Sxb'], cache['q'], cache['log_r'], cache['G']
        f = cache['f'][:, 0]
        B = G.size(0)

        lam = (nu[None, :] + Nx) / (nu[None, :] + q)

        dG_da = (alpha * (G - f[:, None]))                            # [B,S]
        dG_db = (alpha[None, :] * G * lam).unsqueeze(-1) * Sxb         # [B,S,Nx]

        psi1 = torch.special.digamma(0.5 * (nu + Nx)); psi0 = torch.special.digamma(0.5 * nu)
        dlogT_dnu = 0.5 * (psi1 - psi0) - (Nx / (2.0 * nu)) - 0.5 * log_r + (beta[None, :] * q) / (nu[None, :] * (nu[None, :] + q))
        dnu_dc = cache['dnudc'][None, :]
        dG_dc = (alpha[None, :] * G) * dlogT_dnu * dnu_dc              # [B,S]

        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
        Tmat = A_inv_T.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)
        dG_dK = (alpha[None, :] * G).unsqueeze(-1).unsqueeze(-1) * Tmat
        dG_dK = dG_dK[:, :, tri[0], tri[1]]                            # [B,S,Lt]

        dA = dG_da.unsqueeze(1).unsqueeze(1)                           # [B,1,1,S]
        dB = dG_db.permute(0, 2, 1).unsqueeze(1)                       # [B,1,Nx,S]
        dC = dG_dc.unsqueeze(1).unsqueeze(1)                           # [B,1,1,S]
        dK = dG_dK.permute(0, 2, 1).unsqueeze(1)                       # [B,1,Lt,S]

        block = torch.cat([dA, dB, dC, dK], dim=2)                     # [B,1,2+Nx+Lt,S]
        J = block.permute(0, 1, 3, 2).contiguous().view(B, 1, S * (2 + Nx + Lt))
        return J[:, 0] if out_dim is not None else J


    def analytic_normal_equations_from_cache(self, cache, rhs, out_dim=None):
        """
        Fused ``J^T rhs``, ``J^T W J`` and diagonal for the cached forward map.

        ``T_Model`` is a single-output density model; parameters are packed per
        segment as ``[a_logit | b[0:Nx] | c_nu | K_lower[0:Lt]]``.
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
        Jacobian of the *gradient map* ∂f/∂x wrt parameters θ for the Student‑t mixture.
        Returns [B, 1, Nx, S*Pseg] with per‑segment packing:
            [ a | b (Nx) | c (1) | K_lower (Lt) ]  if c_size>0
            [ a | b (Nx) | K_lower (Lt) ]          otherwise
        """
        import math
        with torch.no_grad():
            device, dtype = x.device, x.dtype
            B, Nx = x.shape

            # ---- segments / indexing ------------------------------------------------
            seg_t = torch.as_tensor(segments, device=device, dtype=torch.long)
            S     = seg_t.numel()
            Lt    = (Nx * (Nx + 1)) // 2
            tri   = torch.tril_indices(Nx, Nx, 0, device=device)
            have_c = (self.c_size > 0)
            Pseg  = (2 + Nx + Lt) if have_c else (1 + Nx + Lt)

            # ---- gather params (global softmax on a, then select) -------------------
            alpha, b, A, _, nu, dnudc = self._gather_params(seg_t)   # alpha[S], b[S,Nx], A[S,Nx,Nx], nu[S], dnudc[S]

            # Ω, |det A|, constants ---------------------------------------------------
            AT     = A.transpose(-1, -2)
            Omega  = torch.einsum('sik,skj->sij', A, AT)             # [S,Nx,Nx]
            diagA  = A.diagonal(dim1=-2, dim2=-1).abs().prod(dim=-1) # [S]
            C      = torch.exp(torch.lgamma(0.5*(nu + Nx))
                            - torch.lgamma(0.5*nu)
                            - 0.5 * Nx * (torch.log(nu) + math.log(math.pi)))        # [S]

            # forward pieces on the active subset ------------------------------------
            xb   = x[:, None, :] - b[None, :, :]                     # [B,S,Nx]
            Sxb  = torch.einsum('sij,bsj->bsi', Omega, xb)           # [B,S,Nx] (v)
            q    = (xb * Sxb).sum(dim=-1)                            # [B,S]
            Q    = 1.0 + q / nu.view(1, -1)                          # [B,S]
            beta = 0.5 * (nu + Nx)                                   # [S]
            G    = (C * diagA).view(1, S) * Q.pow(-beta.view(1, S))  # [B,S]
            lam  = ((nu + Nx) / nu).view(1, S) / Q                   # [B,S]

            # gradient (for the 'a' block reference)
            factor    = alpha.view(1, S) * G                         # [B,S] = α ⊙ G
            factor_l  = factor * lam                                 # [B,S] = α ⊙ G ⊙ λ
            g         = -torch.einsum('bs,bsn->bn', factor_l, Sxb)   # [B,Nx]

            # ======================================================================
            # d(∂f/∂x)/d(a)  block  (softmax over segments)
            #   ∂g/∂a_k = -α_k [ G_k λ_k v_k + g ]
            # ======================================================================
            term1_a   = factor_l.unsqueeze(-1) * Sxb                 # [B,S,Nx]
            term2_a   = alpha.view(1, S, 1) * g.view(B, 1, Nx)       # [B,S,Nx]
            dGrad_da  = -(term1_a + term2_a)                         # [B,S,Nx]
            dGrad_da  = dGrad_da.permute(0, 2, 1).unsqueeze(1).unsqueeze(3)  # [B,1,Nx,1,S]

            # ======================================================================
            # d(∂f/∂x)/d(b)  block
            #   For t-mixture: ∂(G λ v)/∂b = G λ [ (2(β+1)/(ν Q)) v vᵀ - Ω ]
            #   ⇒ ∂g/∂b_k = -α_k * that
            # ======================================================================
            rank1     = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)      # [B,S,Nx,Nx]
            gamma_Q   = (2.0 * (beta + 1.0) / nu).view(1, S) / Q     # [B,S]
            diff_b    = gamma_Q.unsqueeze(-1).unsqueeze(-1) * rank1 - Omega.unsqueeze(0)
            dGrad_db  = -factor_l.view(B, S, 1, 1) * diff_b          # [B,S,Nx,Nx]
            dGrad_db  = dGrad_db.permute(0, 2, 3, 1).unsqueeze(1)    # [B,1,Nx,Nx,S]

            # ======================================================================
            # d(∂f/∂x)/d(K_lower)  block
            #   Write h = G λ v, with v = Ω y, y = x-b, u = Aᵀ y.
            #   ∂h/∂A = (∂G/∂A) λ v + G (∂λ/∂A) v + G λ ∂v/∂A
            #   where:
            #     ∂log G/∂A = A^{-T} - λ y yᵀ A                  (uses λ = (ν+d)/(νQ))
            #     ∂λ/∂A     = -(λ/(νQ)) · 2 y uᵀ
            #     ∂v/∂A     = δ_{m,i} u_ℓ + A_{mℓ} y_i
            # ======================================================================
            # A^{-T}
            eye    = torch.eye(Nx, device=device, dtype=dtype).expand(S, Nx, Nx)
            A_inv  = torch.linalg.solve_triangular(A, eye, upper=False)            # [S,Nx,Nx]
            A_invT = A_inv.transpose(-1, -2).contiguous()                           # [S,Nx,Nx]

            # helpers
            outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)                            # [B,S,Nx,Nx]
            u      = torch.einsum('sji,bsj->bsi', A, xb)                            # [B,S,Nx]
            I      = torch.eye(Nx, device=device, dtype=dtype).view(1, 1, Nx, Nx, 1)

            # T_t = A^{-T} - λ y yᵀ A
            T_t    = A_invT.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum('bsij,sjk->bsik', outer, A)                       # [B,S,Nx,Nx]

            # main K-terms: λ [ T_t ⊗ v  +  δ ⊗ u  +  A ⊗ y ]
            term1K = T_t.unsqueeze(2) * Sxb.unsqueeze(-1).unsqueeze(-1)             # [B,S,Nx,Nx,Nx]
            term2K = I * u.unsqueeze(2).unsqueeze(3)                                # [B,S,Nx,Nx,Nx]
            term3K = A.unsqueeze(0).unsqueeze(3) * xb.unsqueeze(2).unsqueeze(4)     # [B,S,Nx,Nx,Nx]
            mainK  = lam.view(B, S, 1, 1, 1) * (term1K + term2K + term3K)           # [B,S,Nx,Nx,Nx]

            # λ-derivative contribution:  + (2 λ /(ν Q))  (v ⊗ y ⊗ u)
            lam_over_nuQ = lam / (nu.view(1, S) * Q)                                # [B,S]
            termLam = (2.0 * lam_over_nuQ).view(B, S, 1, 1, 1) * \
                    ( Sxb.unsqueeze(-1).unsqueeze(-1) *                           # v_m
                        xb .unsqueeze(2).unsqueeze(4) *                             # y_i
                        u  .unsqueeze(2).unsqueeze(3) )                             # u_ℓ

            dGrad_dK_6D = -factor.view(B, S, 1, 1, 1) * mainK + factor.view(B, S, 1, 1, 1) * termLam
            dGrad_dK    = dGrad_dK_6D[:, :, :, tri[0], tri[1]]                      # [B,S,Nx,Lt]
            dGrad_dK    = dGrad_dK.permute(0, 2, 3, 1).unsqueeze(1)                 # [B,1,Nx,Lt,S]

            # ======================================================================
            # d(∂f/∂x)/d(c)  block  (ν via c)
            #   ∂g/∂c = -α [ (∂G/∂c) λ v + G (∂λ/∂c) v ]
            #   with ∂G/∂c = G (∂log T/∂ν) (∂ν/∂c),
            #        ∂λ/∂ν = (q - d)/(ν + q)^2,  ∂λ/∂c = (∂λ/∂ν) (∂ν/∂c).
            # ======================================================================
            if have_c:
                lnQ     = torch.log(Q)                                              # [B,S]
                psi1    = torch.special.digamma(0.5 * (nu + Nx))                    # [S]
                psi0    = torch.special.digamma(0.5 * nu)                           # [S]
                dlogT_dnu_s = 0.5 * (psi1 - psi0) - (Nx / (2.0 * nu))               # [S]
                dlogT_dnu   = dlogT_dnu_s.view(1, S) - 0.5 * lnQ + \
                            (beta.view(1, S) * q) / (nu.view(1, S) * (nu.view(1, S) + q))  # [B,S]

                dlam_dnu = (q - Nx) / (nu.view(1, S) + q).pow(2)                    # [B,S]
                M = ( (factor_l * dlogT_dnu) + (factor * dlam_dnu) ) * dnudc.view(1, S)  # [B,S]
                dGrad_dc = -(M.unsqueeze(-1) * Sxb)                                  # [B,S,Nx]
                dGrad_dc = dGrad_dc.permute(0, 2, 1).unsqueeze(1).unsqueeze(3)       # [B,1,Nx,1,S]
            else:
                dGrad_dc = None

            # ---- concatenate per segment, then flatten to [B, 1, Nx, S*Pseg] ----
            blocks = [dGrad_da, dGrad_db]
            if dGrad_dc is not None: blocks.append(dGrad_dc)
            blocks.append(dGrad_dK)
            dGrad_block = torch.cat(blocks, dim=3)                                   # [B,1,Nx,Pseg,S]
            dGrad_block = dGrad_block.permute(0, 1, 2, 4, 3).contiguous()            # [B,1,Nx,S,Pseg]
            return dGrad_block.view(B, 1, Nx, S * Pseg)


    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Jacobian of the input-gradient map with respect to parameters.

        Returns ``[B,1,Nx,P]`` for ``out_dim is None`` and ``[B,Nx,P]`` for a
        selected output, with per-segment packing
        ``[a_logit | b[0:Nx] | c_nu | K_lower[0:Lt]]``.
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri = cache['tri']
            alpha, nu, beta = cache['alpha'], cache['nu'], cache['beta']
            A, A_invT = cache['A'], cache['A_inv_T']
            xb, Sxb, q, G = cache['xb'], cache['Sxb'], cache['q'], cache['G']
            dnudc = cache.get('dnudc', None)
            B = G.size(0)
            Pseg = cache.get('Pseg', 2 + Nx + Lt)
            Q = cache.get('Q', 1.0 + q / nu.view(1, S))

            lam = ((nu + Nx) / nu).view(1, S) / Q
            factor = alpha.view(1, S) * G
            factor_l = factor * lam
            grad_f = -torch.einsum('bs,bsn->bn', factor_l, Sxb)

            term1_a = factor_l.unsqueeze(-1) * Sxb
            term2_a = alpha.view(1, S, 1) * grad_f.view(B, 1, Nx)
            dGrad_da = -(term1_a + term2_a)
            dGrad_da = dGrad_da.permute(0, 2, 1).contiguous().unsqueeze(-1)       # [B,Nx,S,1]

            rank1 = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)
            gamma_Q = (2.0 * (beta + 1.0) / nu).view(1, S) / Q
            diff_b = gamma_Q.unsqueeze(-1).unsqueeze(-1) * rank1 - cache['Omega'].unsqueeze(0)
            dGrad_db = -factor_l.view(B, S, 1, 1) * diff_b
            dGrad_db = dGrad_db.permute(0, 2, 1, 3).contiguous()                  # [B,Nx,S,Nx]

            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
            uA = torch.einsum('sji,bsj->bsi', A, xb)
            T_t = A_invT.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)
            term1K = T_t.unsqueeze(2) * Sxb.unsqueeze(-1).unsqueeze(-1)
            eye = torch.eye(Nx, dtype=G.dtype, device=G.device).view(1, 1, Nx, Nx, 1)
            term2K = eye * uA.unsqueeze(2).unsqueeze(3)
            term3K = A.unsqueeze(0).unsqueeze(3) * xb.unsqueeze(2).unsqueeze(4)
            mainK = lam.view(B, S, 1, 1, 1) * (term1K + term2K + term3K)
            lam_over_nuQ = lam / (nu.view(1, S) * Q)
            termLam = (2.0 * lam_over_nuQ).view(B, S, 1, 1, 1) * (
                Sxb.unsqueeze(-1).unsqueeze(-1)
                * xb.unsqueeze(2).unsqueeze(4)
                * uA.unsqueeze(2).unsqueeze(3)
            )
            dGrad_dK_6D = -factor.view(B, S, 1, 1, 1) * mainK + factor.view(B, S, 1, 1, 1) * termLam
            dGrad_dK = dGrad_dK_6D[:, :, :, tri[0], tri[1]].permute(0, 2, 1, 3).contiguous()  # [B,Nx,S,Lt]

            blocks = [dGrad_da, dGrad_db]
            if dnudc is not None and dnudc.numel() > 0:
                lnQ = torch.log(Q)
                psi1 = torch.special.digamma(0.5 * (nu + Nx))
                psi0 = torch.special.digamma(0.5 * nu)
                dlogT_dnu = 0.5 * (psi1 - psi0).view(1, S) - (Nx / (2.0 * nu)).view(1, S) - 0.5 * lnQ + (beta.view(1, S) * q) / (nu.view(1, S) * (nu.view(1, S) + q))
                dlam_dnu = (q - Nx) / (nu.view(1, S) + q).pow(2)
                M = ((factor_l * dlogT_dnu) + (factor * dlam_dnu)) * dnudc.view(1, S)
                dGrad_dc = -(M.unsqueeze(-1) * Sxb).permute(0, 2, 1).contiguous().unsqueeze(-1)  # [B,Nx,S,1]
                blocks.append(dGrad_dc)
            blocks.append(dGrad_dK)

            J_seg = torch.cat(blocks, dim=-1)                                      # [B,Nx,S,Pseg]
            J = J_seg.reshape(B, Nx, S * Pseg).unsqueeze(1).to(self.dtype).contiguous()
            return J[:, 0] if out_dim is not None else J

    # ------------------------------------------------------------------
    # First‑order JVP/VJP in parameter space (f‑semantics):
    # ------------------------------------------------------------------

    # Param JVP: (J_{f,θ} · v)  [B,O] or [B]
    def _pdf_jacobian_blocks_from_cache(self, cache):
        """
        Direction-independent Jacobian blocks, memoized in the cache dict.

        Returns (da, db, dc, dK) with shapes (B,S), (B,S,Nx), (B,S), (B,S,Lt).
        A cache encodes one linearization point (the invariant jvp/vjp already
        rely on), so the blocks — including the digamma terms — are computed
        once and shared by every product against that cache: scalar, batched,
        and normal products all become plain contractions.
        """
        blocks = cache.get("_pdf_jac_blocks", None)
        if blocks is not None:
            return blocks

        Nx = cache['Nx']
        tri = cache['tri']
        alpha, nu, beta = cache['alpha'], cache['nu'], cache['beta']
        A, A_inv_T = cache['A'], cache['A_inv_T']
        xb, Sxb, q, log_r, G = cache['xb'], cache['Sxb'], cache['q'], cache['log_r'], cache['G']
        dnudc = cache['dnudc']

        lam = (nu[None, :] + Nx) / (nu[None, :] + q)

        da = alpha[None, :] * (G - cache['f'][:, 0:1])                         # (B,S)
        db = (alpha[None, :] * G * lam).unsqueeze(-1) * Sxb                    # (B,S,Nx)

        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
        Tmat = A_inv_T.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)
        dK = ((alpha[None, :] * G).unsqueeze(-1).unsqueeze(-1) * Tmat)[:, :, tri[0], tri[1]].contiguous()  # (B,S,Lt)

        psi1 = torch.special.digamma(0.5 * (nu + Nx)); psi0 = torch.special.digamma(0.5 * nu)
        dlogT_dnu = 0.5 * (psi1 - psi0) - (Nx / (2.0 * nu)) - 0.5 * log_r + (beta[None, :] * q) / (nu[None, :] * (nu[None, :] + q))
        dc = (alpha[None, :] * G) * dlogT_dnu * dnudc[None, :]                 # (B,S)

        blocks = (da, db, dc, dK)
        cache["_pdf_jac_blocks"] = blocks
        return blocks

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        G = cache['G']
        if v.dim() == 2 and v.size(1) == 1: v = v[:, 0]
        v = v.reshape(G.size(0), 1).to(G)

        da_b, db_b, dc_b, dK_b = self._pdf_jacobian_blocks_from_cache(cache)

        da = (v * da_b).sum(0)                             # [S]
        db = (v.unsqueeze(-1) * db_b).sum(0)               # [S,Nx]
        dK = (v.unsqueeze(-1) * dK_b).sum(0)               # [S,Lt]
        dc = (v * dc_b).sum(0)                             # [S]

        # pack per segment as [a | b(Nx) | c | K(Lt)]
        JTv = torch.cat([da.unsqueeze(1), db, dc.unsqueeze(1), dK], dim=1)
        return JTv.reshape(1, -1)

    # Param VJP: (J_{f,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
        G = cache["G"]
        Pseg = 2 + Nx + Lt

        v_flat = v.to(G).reshape(-1); assert v_flat.numel() == S * Pseg
        v_seg = v_flat.view(S, Pseg)
        v_a = v_seg[:, 0]
        v_b = v_seg[:, 1:1+Nx]
        v_c = v_seg[:, 1+Nx]
        v_K = v_seg[:, 2+Nx:]

        da, db, dc, dK = self._pdf_jacobian_blocks_from_cache(cache)

        term_a = torch.matmul(da, v_a)                       # [B]
        term_b = torch.einsum('bsn,sn->b', db, v_b)
        term_K = torch.einsum('bsl,sl->b', dK, v_K)
        term_c = torch.matmul(dc, v_c)

        jvp = term_a + term_b + term_K + term_c
        # Contract shared with G_Model: out_dim selected -> (B,); full -> (B,O).
        if out_dim is not None:
            return jvp
        return jvp.unsqueeze(1)

    # ------------------------------------------------------------------
    #  Batched products (same contracts as G_Model's kernels): single
    #  contractions against the memoized Jacobian blocks instead of one
    #  scalar JVP/VJP python call per column (PCG matvecs, Nystrom sketch).
    # ------------------------------------------------------------------
    def analytic_jvp_multi_from_cache(self, cache, V, out_dim=None):
        """Batched JVP ``J V`` for R directions: V (R, S*Pseg) -> (B, R)."""
        Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
        Pseg = 2 + Nx + Lt
        da, db, dc, dK = self._pdf_jacobian_blocks_from_cache(cache)
        Vt = V.to(da).reshape(-1, S, Pseg)                 # (R,S,Pseg)
        v_a = Vt[..., 0]                                   # (R,S)
        v_b = Vt[..., 1:1+Nx]                              # (R,S,Nx)
        v_c = Vt[..., 1+Nx]                                # (R,S)
        v_K = Vt[..., 2+Nx:]                               # (R,S,Lt)
        out = da @ v_a.t() + dc @ v_c.t()                  # (B,R)
        out = out + torch.einsum('bsn,rsn->br', db, v_b)
        out = out + torch.einsum('bsl,rsl->br', dK, v_K)
        return out

    def analytic_vjp_multi_from_cache(self, cache, V, out_dim=None):
        """Batched VJP ``Jᵀ V`` for R vectors: V (B, R) -> (R, S*Pseg)."""
        da, db, dc, dK = self._pdf_jacobian_blocks_from_cache(cache)
        B = da.shape[0]
        Wm = V.reshape(B, -1).to(da)                       # (B,R)
        ga = Wm.t() @ da                                   # (R,S)
        gb = torch.einsum('br,bsn->rsn', Wm, db)           # (R,S,Nx)
        gc = Wm.t() @ dc                                   # (R,S)
        gK = torch.einsum('br,bsl->rsl', Wm, dK)           # (R,S,Lt)
        R = Wm.shape[1]
        return torch.cat(
            [ga.unsqueeze(-1), gb, gc.unsqueeze(-1), gK], dim=-1
        ).reshape(R, -1)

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
        Exact Gauss-Newton / LM Hessian:
            H = Σ_b g_b g_bᵀ  (optionally weighted),
        where g_b = ∂f_b/∂θ and θ is packed per segment as [a | b(Nx) | c(1) | K_lower(Lt)].

        Returns
        -------
        torch.Tensor
            Shape (1, P, P) with P = S * Pseg.
        """
        with torch.no_grad():
            Nx, S, _Lt, Pseg = cache["Nx"], cache["S"], cache["Lt"], cache["Pseg"]
            tri = cache["tri"]

            alpha, nu, beta = cache["alpha"], cache["nu"], cache["beta"]             # [S], [S], [S]
            A, A_inv_T      = cache["A"], cache["A_inv_T"]                           # [S,Nx,Nx], [S,Nx,Nx]
            xb, Sxb         = cache["xb"], cache["Sxb"]                              # [B,S,Nx], [B,S,Nx]
            G, f            = cache["G"], cache["f"]                                 # [B,S],   [B,1]
            dnudc           = cache.get("dnudc", None)                               # [S] or None
            B               = G.size(0)

            # Q (and log Q) for stability; prefer cached Q if present
            if "log_r" in cache:
                lnQ = cache["log_r"]
                Q   = cache["Q"] if "Q" in cache else torch.exp(lnQ)
                q   = cache.get("q", cache.get("r", nu.view(1,-1) * (Q - 1.0)))
            else:
                q   = cache.get("q", cache.get("r"))
                Q   = cache.get("Q", 1.0 + q / nu.view(1, -1))
                lnQ = torch.log(Q) if "Q" in cache else torch.log1p(q / nu.view(1, -1))

            # lambda(x) = (nu + Nx) / (nu + q) = ((nu+Nx)/nu) * (1/Q)
            lam = ((nu + Nx) / nu).view(1, -1) / Q                                   # [B,S]

            # ---- first-order blocks g = ∂f/∂θ ------------------------------------
            delta  = G - f                                                           # [B,S]
            g_a    = alpha.view(1, -1) * delta                                      # [B,S]

            factor = alpha.view(1, -1) * G                                          # [B,S]
            g_b    = (factor * lam).unsqueeze(-1) * Sxb                              # [B,S,Nx]

            outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)                             # [B,S,Nx,Nx]
            Tmat   = A_inv_T.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum('bsij,sjk->bsik', outer, A)                        # [B,S,Nx,Nx]
            g_K    = (factor.unsqueeze(-1).unsqueeze(-1) * Tmat)[:, :, tri[0], tri[1]]  # [B,S,Lt]

            # c-block (if present): ∂f/∂c = α G (∂log T/∂ν) (∂ν/∂c)
            if dnudc is not None and dnudc.numel() > 0:
                psi1      = torch.special.digamma(0.5 * (nu + Nx))                   # [S]
                psi0      = torch.special.digamma(0.5 * nu)                          # [S]
                # ∂log T/∂ν = 0.5(ψ((ν+d)/2)-ψ(ν/2)) - d/(2ν) - 0.5 ln Q + β q/(ν(ν+q))
                # use q if available; if not, recover from Q-1 = q/ν → q = ν(Q-1)
                if q is None: q = nu.view(1, -1) * (Q - 1.0)                         # [B,S]
                dlogT_dnu = (0.5 * (psi1 - psi0)) - (Nx / (2.0 * nu))                # [S]
                dlogT_dnu = dlogT_dnu.view(1, -1) - 0.5 * lnQ + \
                            (beta.view(1, -1) * q) / (nu.view(1, -1) * (nu.view(1, -1) + q))  # [B,S]
                g_c = factor * dlogT_dnu * dnudc.view(1, -1)                         # [B,S]
                # pack: [a | b | c | K]
                Gmat = torch.cat([g_a.unsqueeze(-1), g_b, g_c.unsqueeze(-1), g_K], dim=2)  # [B,S, 2+Nx+Lt]
            else:
                # no c-parameters for this model
                Gmat = torch.cat([g_a.unsqueeze(-1), g_b, g_K], dim=2)               # [B,S, 1+Nx+Lt]

            # flatten segments → (B, P)
            Gmat = Gmat.view(B, S * Pseg).contiguous()                                # [B, P]

            # ---- accumulate H = Σ_b w_b G_bᵀ G_b --------------------------------
            sw = cache.get("sample_weights", None)
            if sw is None:
                H = torch.einsum('bi,bj->ij', Gmat, Gmat)                             # [P,P]
            else:
                w = torch.as_tensor(sw, device=Gmat.device, dtype=Gmat.dtype).flatten()  # [B]
                H = torch.einsum('b,bi,bj->ij', w, Gmat, Gmat)                        # [P,P]

            return H.unsqueeze(0).to(self.dtype).contiguous()                          # (1,P,P)

    # Exact diagonal of Gauss–Newton/LM Hessian in θ for f  [O,P] or [1,P]
    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
        tri = cache['tri']
        alpha, nu, beta = cache['alpha'], cache['nu'], cache['beta']
        A, A_inv_T, _Omega = cache['A'], cache['A_inv_T'], cache['Omega']
        xb, Sxb, q, log_r, G = cache['xb'], cache['Sxb'], cache['q'], cache['log_r'], cache['G']
        B = G.size(0)

        w_raw = cache.get('sample_weights', None)
        if w_raw is None:
            w_b = G.new_ones(B); w_bN = G.new_ones(B, Nx)
        else:
            w = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
            if w.ndim == 1: w_b = w; w_bN = w[:, None].expand(B, Nx)
            elif w.ndim == 2 and w.size(1) == 1: w_b = w[:, 0]; w_bN = w_b[:, None].expand(B, Nx)
            elif w.ndim == 2 and w.size(1) == Nx: w_bN = w; w_b = w.mean(1)
            elif w.ndim == 3 and w.size(1) == 1 and w.size(2) == Nx: w_bN = w[:, 0, :]; w_b = w_bN.mean(1)
            else: w_b = G.new_ones(B); w_bN = G.new_ones(B, Nx)

        lam = (nu[None, :] + Nx) / (nu[None, :] + q)

        diag_a = torch.einsum('b,bs->s', w_b, (alpha * (G - cache['f'][:, 0:1])).pow(2))

        g_b = (alpha[None, :] * G * lam).unsqueeze(-1) * Sxb
        diag_b = torch.einsum('bn,bsn->sn', w_bN, g_b.pow(2))

        psi1 = torch.special.digamma(0.5 * (nu + Nx)); psi0 = torch.special.digamma(0.5 * nu)
        dlogT_dnu = 0.5 * (psi1 - psi0) - (Nx / (2.0 * nu)) - 0.5 * log_r + (beta[None, :] * q) / (nu[None, :] * (nu[None, :] + q))
        dnu = (alpha[None, :] * G) * dlogT_dnu * cache['dnudc'][None, :]
        diag_c = torch.einsum('b,bs->s', w_b, dnu.pow(2))

        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
        Tmat = A_inv_T.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)
        g_K = (alpha[None, :] * G).unsqueeze(-1).unsqueeze(-1) * Tmat
        g_K = g_K[:, :, tri[0], tri[1]]
        diag_K = torch.einsum('b,bsl->sl', w_b, g_K.pow(2))

        diag = torch.cat([diag_a[:, None], diag_b, diag_c[:, None], diag_K], dim=1)
        return diag.view(1, S * (2 + Nx + Lt)).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Gradient model (∂f/∂x) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for gradient model: (J_{∂f/∂x,θ} · v)  [B,O,Nx] or [B,Nx]
    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        (∂_θ ∇_x f) · v   for T_Model

        Gradient map (per sample b):
            ∇_x f_b = - Σ_s α_s · G_{b,s} · λ_{b,s} · Ω_s (x_b - b_s)
        where  y_{b,s} = x_b - b_s,
                Ω_s = A_s A_s^T,
                q_{b,s} = y_{b,s}^T Ω_s y_{b,s},
                λ_{b,s} = (ν_s + Nx) / (ν_s + q_{b,s}).

        Input
        -----
        v : direction in parameter block-space (OSTP per segment):
            [ a | b(Nx) | c(1) | K_lower(Lt) ] for each segment, packed over S.

        Output
        ------
        Jv : (B, Nx) if out_dim is not None, else (B, 1, Nx) to match tensor-API
        """
        with torch.no_grad():
            # --------------------------- geometry / cache ---------------------------
            Nx, S, Lt   = cache['Nx'], cache['S'], cache['Lt']                # ints
            tri         = cache['tri']                                        # [2, Lt]

            alpha       = cache['alpha']                                      # [S]
            nu          = cache['nu']                                         # [S]
            beta        = cache['beta']                                       # [S]

            A           = cache['A']                                          # [S,Nx,Nx] (lower-tri)
            A_inv_T     = cache['A_inv_T']                                    # [S,Nx,Nx]
            Omega       = cache['Omega']                                      # [S,Nx,Nx]

            xb          = cache['xb']                                         # [B,S,Nx], y = x - b
            Sxb         = cache['Sxb']                                        # [B,S,Nx] = Ω y
            q           = cache.get('q', cache.get('r'))                      # [B,S]
            G           = cache['G']                                          # [B,S]
            G.size(0)

            # Q and logQ (stable if present)
            nu_         = nu.view(1, -1)                                      # [1,S]
            Q           = cache.get('Q', 1.0 + q / nu_)                       # [B,S]
            logQ        = cache.get('log_r', torch.log(Q))                    # [B,S]

            # flags / per-seg size
            has_c       = ('dnudc' in cache) and cache['dnudc'].numel() > 0
            Pseg        = (2 + Nx + Lt) if has_c else (1 + Nx + Lt)

            # --------------------------- unpack direction --------------------------
            v_flat = v.reshape(-1).to(G)                                      # [S*Pseg]
            assert v_flat.numel() == S * Pseg, "v has wrong length for (S,Pseg)"
            v_seg  = v_flat.view(S, Pseg)                                     # [S,Pseg]

            da = v_seg[:, 0]                                                  # [S]
            db = v_seg[:, 1:1+Nx]                                             # [S,Nx]
            if has_c:
                dc = v_seg[:, 1+Nx]                                           # [S]
                vK = v_seg[:, 2+Nx:]                                          # [S,Lt]
            else:
                vK = v_seg[:, 1+Nx:]                                          # [S,Lt]

            # lift lower-tri pack -> dA (same structure as A)
            dA = torch.zeros(S, Nx, Nx, dtype=G.dtype, device=G.device)       # [S,Nx,Nx]
            dA[:, tri[0], tri[1]] = vK

            # --------------------------- common scalars ----------------------------
            lam     = (nu_ + Nx) / (nu_ + q)                                  # [B,S]
            inv_nuq = 1.0 / (nu_ + q)                                         # [B,S]
            factor  = alpha.view(1, -1) * G                                   # [B,S] = α ⊙ G

            # helpers for K-terms
            u   = torch.einsum('sji,bsj->bsi', A,  xb)                         # [B,S,Nx] = A^T y
            # y y^T
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                        # [B,S,Nx,Nx]

            # =============================== a-block ===============================
            # δα_s = α_s (da_s - Σ_t α_t da_t)  ⇒  Jv_a = -Σ_s δα_s · (G λ Sxb)
            g      = -torch.einsum('bs,bsn->bn', factor * lam, Sxb)            # [B,Nx] = ∇_x f
            s_a    = alpha * da                                                # [S]
            Jv_a   = -torch.einsum('bs,bsn,s->bn', G * lam, Sxb, s_a) \
                    - (s_a.sum()) * g                                         # [B,Nx]

            # =============================== b-block ===============================
            # Two pieces: through q (λ,G) and through Sxb (Ω db).
            proj   = torch.einsum('bsn,sn->bs', Sxb, db)                       # [B,S] = <Ωy, db>
            # χ_b as used in code: lam*χ_b = lam*lam + 2*lam/(ν+q)
            chi_b  = lam * lam + 2.0 * lam * inv_nuq                           # [B,S]
            Jv_b1  = -torch.einsum('bs,bsn->bn', (factor * proj * chi_b), Sxb) # [B,Nx]
            Om_db  = torch.einsum('sij,sj->si', Omega, db)                     # [S,Nx]
            Jv_b2  =  torch.einsum('bs,sn->bn', factor * lam, Om_db)           # [B,Nx]

            # =============================== K-block ===============================
            # Split into: K1 (via log|A| and q in λ,G), K2 (via Ω in Sxb), K3 (q-path)

            # -- K1: inner = ⟨ (A^{-T} - lam * (y y^T) A) , dA ⟩
            T      = A_inv_T.unsqueeze(0) - \
                    lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)  # [B,S,Nx,Nx]
            inner  = torch.einsum('bsij,sij->bs', T, dA)                          # [B,S]
            Jv_k1  = -torch.einsum('bs,bsn->bn', factor * lam * inner, Sxb)       # [B,Nx]

            # -- K2: dSxb = dΩ · y = (dA) A^T y + A (dA)^T y = dA u + A dA^T y
            dA_u       = torch.einsum('sij,bsj->bsi', dA, u)                      # [B,S,Nx]
            dA_T_y     = torch.einsum('sji,bsj->bsi', dA, xb)                     # [B,S,Nx] = (dA)^T y
            A_dA_T_y   = torch.einsum('sij,bsj->bsi', A,  dA_T_y)                 # [B,S,Nx]
            Jv_k2a     = -torch.einsum('bs,bsn->bn', factor * lam, dA_u)          # [B,Nx]
            Jv_k2b     = -torch.einsum('bs,bsn->bn', factor * lam, A_dA_T_y)      # [B,Nx]

            # -- K3 (FIXED): q-pathway via λ,G; need y^T dA (A^T y) = (y^T dA) · u
            y_T_dA     = torch.einsum('bsi,sij->bsj', xb, dA)                     # [B,S,Nx] = y^T dA
            inner_u    = (y_T_dA * u).sum(-1)                                     # [B,S] = y^T dA (A^T y)
            Jv_k3      =  torch.einsum('bs,bsn->bn', factor * (2.0 * lam * inv_nuq) * inner_u, Sxb)  # [B,Nx]

            # accumulate K
            Jv_K = Jv_k1 + Jv_k2a + Jv_k2b + Jv_k3

            # =============================== c-block ===============================
            # ν-pathway (if present): only through G and λ (Sxb independent of ν)
            if has_c:
                dnudc   = cache['dnudc']                                          # [S]
                # d log G / d ν
                psi1    = torch.special.digamma(0.5 * (nu + Nx))                  # [S]
                psi0    = torch.special.digamma(0.5 *  nu      )                  # [S]
                dlogG   = (0.5 * (psi1 - psi0)) - (Nx / (2.0 * nu))               # [S]
                dlogG   = dlogG.view(1, -1) - 0.5 * logQ + \
                        (beta.view(1, -1) * q) / (nu_ * (nu_ + q))              # [B,S]

                # d λ / d ν = (q - Nx) / (ν + q)^2
                dlam    = (q - Nx) / ((nu_ + q) * (nu_ + q))                      # [B,S]

                # δ(G λ) = G * ( dλ + λ d log G ) * δν
                s_c     = factor * (dlam + lam * dlogG) * (dnudc.view(1,-1) * dc.view(1,-1))  # [B,S]
                Jv_c    = -torch.einsum('bs,bsn->bn', s_c, Sxb)                   # [B,Nx]
            else:
                Jv_c    = 0.0

            # =============================== sum & return =========================
            Jv = Jv_a + Jv_b1 + Jv_b2 + Jv_K + (Jv_c if isinstance(Jv_c, torch.Tensor) else 0.0)
            Jv = Jv.to(self.dtype).contiguous()                                   # [B,Nx]

            # match public tensor-API shape convention
            return Jv if out_dim is not None else Jv.unsqueeze(1)                 # (B,Nx) or (B,1,Nx)

    # Param VJP for gradient model: (J_{∂f/∂x,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def grad_analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product for the *gradient* model of T_Model:

            ∇_x f_b = - Σ_s α_s · G_{b,s} · λ_{b,s} · Ω_s (x_b - b_s),
            with  λ_{b,s} = (ν_s + Nx) / (ν_s + q_{b,s}),  q_{b,s} = (x_b-b_s)^T Ω_s (x_b-b_s).

        Given v(b,m) (or v(b,1,m)) returns (J_{∂f/∂x})^T · v packed per segment as
            [ a | b(=Nx) | c(=1) | K_lower(=Lt) ]  of total length S*(2+Nx+Lt).
        """
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']               # [S]
            nu    = cache['nu']                  # [S]
            beta  = cache['beta']                # [S]
            A     = cache['A']                   # [S,Nx,Nx]
            A_invT= cache['A_inv_T']             # [S,Nx,Nx]
            Omega = cache['Omega']               # [S,Nx,Nx]
            xb    = cache['xb']                  # [B,S,Nx]
            Sxb   = cache['Sxb']                 # [B,S,Nx]
            q     = cache['q']                   # [B,S]
            logQ  = cache['log_r']               # [B,S] = log(1 + q/nu)
            G     = cache['G']                   # [B,S]
            dnudc = cache['dnudc']               # [S]
            B     = G.size(0)

            # Normalize v → [B,Nx]
            v_flat = v.reshape(B, -1) if v.dim() == 2 else v.reshape(B, Nx)

            # Common intermediates
            lam    = (nu.view(1, -1) + Nx) / (nu.view(1, -1) + q)          # [B,S]
            factor = alpha.view(1, -1) * G                                  # [B,S]
            cproj  = torch.einsum('bm,bsm->bs', v_flat, Sxb)                # [B,S]
            Sv     = torch.einsum('sij,bj->bsi', Omega, v_flat)             # [B,S,Nx]
            AT     = A.transpose(-1, -2)
            AT_xb  = torch.einsum('sij,bsj->bsi', AT, xb)                   # [B,S,Nx] = A^T (x-b)
            AT_v   = torch.einsum('sij,bj->bsi',  AT, v_flat)               # [B,S,Nx] = A^T v
            denom  = nu.view(1, -1) + q                                     # [B,S]

            # ------------------------------------------------------------------
            # g_a : wrt mixing logits a  (∂⟨v,∇f⟩/∂a_j)
            #  = -α_j [ Σ_b G_j λ_j c_{b,j}  -  Σ_b Σ_s α_s G_s λ_s c_{b,s} ]
            # ------------------------------------------------------------------
            Glc_sum_s = (G * lam * cproj).sum(dim=0)                        # [S]
            total     = (factor * lam * cproj).sum()                        # scalar
            g_a_vec   = -alpha * (Glc_sum_s - total)                        # [S]

            # ------------------------------------------------------------------
            # g_b : wrt means b_s
            # v^T ∂(∇f)/∂b = -α_s [ Σ_b G_s (λ^2 + 2 λ/(ν+q)) c Sxb
            #                         - Σ_b G_s λ (Ω v) ]
            # ------------------------------------------------------------------
            chi_b = lam*lam + 2.0 * lam / denom                             # [B,S]
            termA = torch.einsum('bs,bsn->sn', (G * cproj * chi_b), Sxb)    # [S,Nx]
            termB = torch.einsum('bs,bsi->si', (G * lam), Sv)               # [S,Nx]
            g_b_mat = (-alpha[:, None]) * termA + (alpha[:, None]) * termB  # [S,Nx]

            # ------------------------------------------------------------------
            # g_K : wrt lower-tri A (packed as K_lower)
            # v^T ∂(∇f)/∂A_s = -α_s [ c G ( λ A^{-T} - λ^2 y y^T A )
            #                        + G λ ( v (A^T y)^T + y (A^T v)^T )
            #                        - 2 c G (λ/(ν+q)) y (A^T y)^T ]
            # ------------------------------------------------------------------
            outer  = xb.unsqueeze(-1) * xb.unsqueeze(-2)                     # [B,S,Nx,Nx] = y y^T
            # λ A^{-T} - λ^2 (y y^T) A
            Tlam   = lam.unsqueeze(-1).unsqueeze(-1) * A_invT.unsqueeze(0) - \
                    (lam*lam).unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)

            # rank-1 helpers (keep these)
            vwT   = torch.einsum('bi,bsj->bsij', v_flat, AT_xb)   # v (A^T y)^T
            yATv  = torch.einsum('bsi,bsj->bsij', xb,     AT_v)   # y (A^T v)^T
            YuT   = torch.einsum('bsi,bsj->bsij', xb,     AT_xb)  # y (A^T y)^T  <-- this is the one

            # K1 (unchanged structure)
            Tlam = (lam.unsqueeze(-1).unsqueeze(-1) * A_invT.unsqueeze(0) -
                    (lam*lam).unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A))
            gK_part1 = -torch.einsum('bs,bsij->sij', (factor * cproj), Tlam)

            # K2 (unchanged)
            gK_part2 = -torch.einsum('bs,bsij->sij', (factor * lam), (vwT + yATv))

            # K3: coefficient is 2*lam/(nu+q), and the rank-1 is YuT
            kappa    = 2.0 * lam / denom
            gK_part3 =  torch.einsum('bs,bsij->sij', (factor * cproj * kappa), YuT)

            gK_mat = gK_part1 + gK_part2 + gK_part3
            gK_lt  = gK_mat[:, tri[0], tri[1]]

            # ------------------------------------------------------------------
            # g_c : wrt ν via c (single parameter per segment)
            # d(Gλ)/dν = λ G dlogG/dν + G dλ/dν,   dλ/dν = (q - Nx)/(ν+q)^2,
            # dν/dc = sigmoid(c).
            # ------------------------------------------------------------------
            psi1 = torch.special.digamma(0.5 * (nu + Nx))                   # [S]
            psi0 = torch.special.digamma(0.5 * nu)                          # [S]
            dlogG_dnu = (0.5 * (psi1 - psi0)) - (Nx / (2.0 * nu))           # [S]
            dlogG_dnu = dlogG_dnu.view(1, -1) - 0.5 * logQ + \
                        (beta.view(1, -1) * q) / (nu.view(1, -1) * (nu.view(1, -1) + q))   # [B,S]
            dlam_dnu  = (q - Nx) / (denom * denom)                          # [B,S]
            dH_dnu    = lam * G * dlogG_dnu + G * dlam_dnu                  # [B,S]
            g_c_vec   = -alpha * (dnudc * torch.einsum('bs,bs->s', cproj, dH_dnu))  # [S]

            # ----- pack [a | b | c | K_lower]  →  (1, S*Pseg) ----------------
            g_a = g_a_vec[:, None]                                          # [S,1]
            g_c = g_c_vec[:, None]                                          # [S,1]
            g_seg = torch.cat((g_a, g_b_mat, g_c, gK_lt), dim=1)            # [S, 2+Nx+Lt]
            g_out = g_seg.view(1, S * (2 + Nx + Lt)).to(self.dtype).contiguous()
            return g_out

    # Gauss–Newton/LM Hessian in θ for gradient model: J_{∂f/∂x,θ}ᵀ J_{∂f/∂x,θ}  [O,P,P]/[1,P,P]
    def grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Gauss–Newton / LM Hessian for the *gradient* model of T_Model:
            H_grad = J_grad^T J_grad,  with  J_grad = ∂(∇_x f) / ∂θ.

        Packing per segment:
            with c:  [a | b (Nx) | c (1) | K_lower (Lt)]  → Pseg = 2 + Nx + Lt
            w/o  c:  [a | b (Nx)         | K_lower (Lt)]  → Pseg = 1 + Nx + Lt

        Returns
        -------
        Tensor of shape (1, S*Pseg, S*Pseg), PSD; dtype matches model parameters.
        """
        import torch
        with torch.no_grad():
            Nx   = cache['Nx']
            S    = cache['S']
            Lt   = cache['Lt']
            tri  = cache['tri']

            alpha = cache['alpha']                 # [S]
            G     = cache['G']                     # [B,S]
            xb    = cache['xb']                    # [B,S,Nx] (y := x - b)
            Sxb   = cache['Sxb']                   # [B,S,Nx] (Ω y)
            A     = cache['A']                     # [S,Nx,Nx]
            A_invT= cache['A_inv_T']               # [S,Nx,Nx]
            Omega = cache['Omega']                 # [S,Nx,Nx]
            nu    = cache['nu']                    # [S]
            dnudc = cache.get('dnudc', None)       # [S] if c exists

            B = G.size(0)

            # ---- quadratic form and Student‑t scalars ------------------------------
            if 'q' in cache:
                q = cache['q']                    # [B,S]
            elif 'r' in cache:                    # legacy name
                q = cache['r']
            else:
                Q = cache['Q']
                q = nu.view(1, -1) * (Q - 1.0)
            nu_plus_q = nu.view(1, -1) + q
            lam = (nu.view(1, -1) + Nx) / nu_plus_q          # (ν + d)/(ν + q)
            lam2p = lam*lam + 2.0 * lam / nu_plus_q          # λ^2 + 2λ/(ν+q)

            factor  = alpha.view(1, S) * G                   # [B,S]
            grad_f  = -torch.einsum('bs,bsn->bn', factor * lam, Sxb)  # ∇f(x)  [B,Nx]

            # ======================================================================
            # J_grad blocks: ∂(∇f)/∂θ  with shapes [B, Nx_out, S, *param_block*]
            # ----------------------------------------------------------------------
            # a-block: ∂(∇f)/∂a_j = α_j ( ∇G_j - ∇f ),  with  ∇G_j = -λ_j G_j Sxb_j
            # ======================================================================
            wj   = -G.unsqueeze(-1) * lam.unsqueeze(-1) * Sxb        # [B,S,Nx]
            J_a  = alpha.view(1, S, 1) * (wj - grad_f[:, None, :])   # [B,S,Nx]
            J_a  = J_a.permute(0, 2, 1).contiguous().unsqueeze(-1)   # [B,Nx,S,1]

            # ======================================================================
            # b-block: ∂(∇f)/∂b_k = α_k G_k [ λ_k Ω_k - (λ_k^2 + 2λ_k/(ν+q)) (Sxb_k Sxb_kᵀ) ]
            # ======================================================================
            Sxb_outer = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)                 # [B,S,Nx,Nx]
            J_b_full  = factor.view(B, S, 1, 1) * ( lam.view(B, S, 1, 1) * Omega.unsqueeze(0)
                                                - lam2p.view(B, S, 1, 1) * Sxb_outer )     # [B,S,Nx,Nx]
            J_b       = J_b_full.permute(0, 2, 1, 3).contiguous()               # [B,Nx,S,Nx]

            # ======================================================================
            # K-block (lower-tri of A): ∂(∇f)/∂A_{ij}
            #   y:=x-b,  u:=Aᵀ y,  v:=Ω y = Sxb.
            #   ∂(∇f)/∂A = -α { [∂(Gλ)/∂A] v + (Gλ) ∂v/∂A } with
            #     ∂(G)/∂A = G [A^{-T} - λ y yᵀ A],  ∂λ/∂A = - 2λ/(ν+q) y yᵀ A,
            #     ∂v_m/∂A_{ij} = δ_{m,i} u_j + A_{m j} y_i.
            # ⇒ J_K = -αG [ λ (A^{-T}) v  - (λ^2 + 2λ/(ν+q)) (y_i u_j) v  + λ y_i A_{:,j} + λ u_j e_i ].
            # ======================================================================
            u     = torch.einsum('sji,bsj->bsi', A, xb)                         # [B,S,Nx]
            SxbE  = Sxb.unsqueeze(3).unsqueeze(4)                                # [B,S,Nx,1,1]
            AinvE = A_invT.unsqueeze(0).unsqueeze(2)                             # [1,S,1,Nx,Nx]
            termA = SxbE * AinvE                                                 # [B,S,Nx,I,J]
            YI    = xb.unsqueeze(2).unsqueeze(4)                                 # [B,S,1,I,1]
            UJ    = u.unsqueeze(2).unsqueeze(3)                                  # [B,S,1,1,J]
            termB = YI * UJ * SxbE                                               # [B,S,Nx,I,J]
            A_mj  = A.unsqueeze(0).unsqueeze(3)                                  # [1,S,Nx,1,J]
            termC = YI * A_mj                                                    # [B,S,Nx,I,J]
            eyeMI = torch.eye(Nx, dtype=G.dtype, device=G.device).view(1,1,Nx,Nx,1)
            termD = eyeMI * UJ                                                   # [B,S,Nx,I,J]

            lam_e  = lam.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)               # [B,S,1,1,1]
            lam2pE = lam2p.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)             # [B,S,1,1,1]
            J_K_5d = -factor.view(B, S, 1, 1, 1) * ( lam_e*termA - lam2pE*termB + lam_e*termC + lam_e*termD )
            J_K_lt = J_K_5d[:, :, :, tri[0], tri[1]]                             # [B,S,Nx,Lt]
            J_K    = J_K_lt.permute(0, 2, 1, 3).contiguous()                     # [B,Nx,S,Lt]

            # ======================================================================
            # c-block (if present): ∂(∇f)/∂c = -α [∂(Gλ)/∂ν * dν/dc] v
            # where  ∂(Gλ)/∂ν = G [ λ ∂log G/∂ν + (q - d) / (ν + q)^2 ].
            # ======================================================================
            has_c = (cache.get('Pseg', 1 + Nx + Lt) == 2 + Nx + Lt)
            if has_c and dnudc is not None and dnudc.numel() > 0:
                lnQ     = torch.log1p(q / nu.view(1, -1))                        # [B,S]
                psi1    = torch.special.digamma(0.5 * (nu + Nx))                 # [S]
                psi0    = torch.special.digamma(0.5 * nu)                        # [S]
                dlogG   = 0.5*(psi1 - psi0) - (Nx/(2.0*nu))                      # [S]
                dlogG   = dlogG.view(1, -1) - 0.5*lnQ + \
                        (((nu + Nx)/2.0).view(1, -1) * q) / (nu.view(1, -1) * (nu.view(1, -1) + q))  # [B,S]
                dlam_dnu = (q - Nx) / (nu_plus_q * nu_plus_q)                    # [B,S]

                J_c_scal = - (factor * (lam * dlogG + dlam_dnu)) * dnudc.view(1, -1)  # [B,S]
                J_c      = J_c_scal.unsqueeze(-1) * Sxb                               # [B,S,Nx]
                J_c      = J_c.permute(0, 2, 1).unsqueeze(-1).contiguous()            # [B,Nx,S,1]
                J_seg    = torch.cat([J_a, J_b, J_c, J_K], dim=-1)                    # [B,Nx,S, 2+Nx+Lt]
                Pseg     = 2 + Nx + Lt
            else:
                J_seg    = torch.cat([J_a, J_b, J_K], dim=-1)                         # [B,Nx,S, 1+Nx+Lt]
                Pseg     = 1 + Nx + Lt

            # flatten segments and accumulate H
            J_flat = J_seg.view(B, Nx, S * Pseg)                                      # [B,Nx,P]

            sw = cache.get('sample_weights', None)
            if sw is None:
                H = torch.einsum('bni,bnj->ij', J_flat, J_flat)                       # [P,P]
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:               w_eff = w[:, None].expand(B, Nx)      # [B,Nx]
                elif w.ndim == 2:
                    if   w.size(1) == 1:        w_eff = w[:, :1].expand(B, Nx)        # [B,1] → [B,Nx]
                    elif w.size(1) == Nx:       w_eff = w                              # [B,Nx]
                    else:                        w_eff = w.squeeze(-1)[:, None].expand(B, Nx)
                elif w.ndim == 3:
                    if   w.size(2) == 1:        w_eff = w.squeeze(-1)                  # [B,Nx,1] → [B,Nx]
                    elif w.size(1) == 1:        w_eff = w[:, 0, :]                     # [B,1,Nx] → [B,Nx]
                    else:                        w_eff = w.reshape(B, -1).mean(-1, keepdim=True).expand(B, Nx)
                else:
                    w_eff = torch.ones(B, Nx, device=J_flat.device, dtype=J_flat.dtype)
                H = torch.einsum('bn,bni,bnj->ij', w_eff, J_flat, J_flat)             # [P,P]

            return H.unsqueeze(0).to(self.dtype).contiguous()                          # (1,P,P)

    # Diagonal of Gauss–Newton/LM Hessian in θ for gradient model  [O,P]/[1,P]
    def grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian for the *gradient* model of T_Model,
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
                'xb' [B,S,Nx], 'Sxb' [B,S,Nx],  # v := Ω (x-b)
                'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'Omega' [S,Nx,Nx],
                'nu' [S], 'beta' [S], 'Q' [B,S], 'r' [B,S],
                'tri' (lower-tri indices), 'Pseg', and (optionally) 'dnudc' and 'sample_weights'.
            Packing per segment (Pseg):
                [a, b (Nx), c (1 if present), K_lower (Lt)] with Lt = Nx·(Nx+1)/2.
        out_dim : int | None
            Present for API symmetry; ignored (single-output PDF ⇒ O=1).

        Returns
        -------
        torch.Tensor
            Diagonal of the GN Hessian for the gradient model with shape (1, S*Pseg),
            dtype identical to the network parameters.
        """
        with torch.no_grad():
            x    = cache['x']                  # [B,Nx] (device/dtype anchor)
            Nx   = cache['Nx']
            S    = cache['S']
            cache['Lt']
            tri  = cache['tri']
            Pseg = cache['Pseg']

            alpha = cache['alpha']             # [S]
            G     = cache['G']                 # [B,S]
            cache['f']                 # [B,1]
            xb    = cache['xb']                # [B,S,Nx]  (y := x-b)
            v     = cache['Sxb']               # [B,S,Nx]  (v := Ω y)
            A     = cache['A']                 # [S,Nx,Nx]
            AinvT = cache['A_inv_T']           # [S,Nx,Nx]
            Omega = cache['Omega']             # [S,Nx,Nx]
            nu    = cache['nu']                # [S]
            beta  = cache['beta']              # [S]
            Q     = cache['Q']                 # [B,S]
            r     = cache['r']                 # [B,S]
            dnudc = cache.get('dnudc', None)   # [S] or None

            B = x.size(0)

            # --------------------- map sample weights to [B,Nx] ---------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_bN = x.new_ones(B, Nx)                                    # [B,Nx]
            else:
                w = torch.as_tensor(w_raw, device=x.device, dtype=x.dtype)
                if w.ndim == 1:
                    w_bN = w[:, None].expand(B, Nx)                         # [B] -> [B,Nx]
                elif w.ndim == 2:
                    if   w.size(1) == 1:  w_bN = w[:, :1].expand(B, Nx)     # [B,1] -> [B,Nx]
                    elif w.size(1) == Nx:  w_bN = w                          # [B,Nx]
                    else:                 w_bN = w.mean(1, keepdim=True).expand(B, Nx)
                else:
                    if w.size(-1) == Nx:
                        w_bN = w.reshape(B, -1, Nx).mean(1)                 # [...,Nx] -> [B,Nx]
                    else:
                        w_bN = x.new_ones(B, Nx)

            # --------------------- common Student-t intermediates -------------------
            # λ = (ν + d)/(ν + q)  with q := r;   χ = λ^2 + 2λ/(ν + q)
            lam = ((nu + Nx) / nu).view(1, -1) / Q                           # [B,S]
            inv_nu_plus_q = 1.0 / (nu.view(1, -1) * Q)                       # [B,S]
            chi = lam * lam + 2.0 * lam * inv_nu_plus_q                      # [B,S]

            # factor sets
            factor    = (alpha.view(1, S) * G)                                # [B,S]
            factor_l  = factor * lam                                          # [B,S]  = α G λ
            M2        = factor.pow(2)                                         # [B,S]  = (α G)^2
            M2_l      = factor_l.pow(2)                                       # [B,S]  = (α G λ)^2

            # u = A^T y  (per batch/segment)
            u = torch.einsum('bsi,sij->bsj', xb, A)                           # [B,S,Nx]

            # --------------------- a-block: ∂∇f/∂a_k -------------------------------
            # ∂∇f/∂a_k = -α_k ( G_k λ_k v_k - Σ_s α_s G_s λ_s v_s )
            h  = (factor_l.unsqueeze(-1) * v).sum(dim=1)                      # [B,Nx]
            za = factor_l.unsqueeze(-1) * v - alpha.view(1, S, 1) * h.unsqueeze(1)  # [B,S,Nx]
            diag_a = (w_bN[:, None, :] * za.pow(2)).sum(dim=(0, 2))           # [S]

            # --------------------- b-block: ∂∇f/∂b_k -------------------------------
            # J_b = -α G [ χ v v^T - λ Ω ]  ⇒ column-wise diag under weights
            Svv   = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                 # [B,S]
            termA = (chi * chi).unsqueeze(-1) * v.pow(2) * Svv.unsqueeze(-1)  # [B,S,Nx]
            z     = w_bN[:, None, :] * v                                      # [B,S,Nx]
            tB    = torch.einsum('snj,bsn->bsj', Omega, z)                    # [B,S,Nx]
            termB = 2.0 * (chi * lam).unsqueeze(-1) * v * tB                  # [B,S,Nx]
            termC = (lam * lam).unsqueeze(-1) * torch.einsum('bn,snj,snj->bsj', w_bN, Omega, Omega)  # [B,S,Nx]
            diag_b = (M2.unsqueeze(-1) * (termA - termB + termC)).sum(dim=0)  # [S,Nx]

            # --------------------- K-block: ∂∇f/∂A (lower-tri) ----------------------
            # d(αGλ v) = αG [ (λ A^{-T} - χ Y A) : dA ] v + αG λ [ dA (A^T y) + A (dA)^T y ]
            y      = xb                                                       # [B,S,Nx]
            outer  = y.unsqueeze(-1) * y.unsqueeze(-2)                        # [B,S,Nx,Nx] = Y
            T_hat  = (lam.unsqueeze(-1).unsqueeze(-1) * AinvT.unsqueeze(0)) \
                - (chi.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A))    # [B,S,Nx,Nx]

            # weighted helpers
            Svv    = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                # [B,S]
            wv_i   = w_bN[:, None, :] * v                                     # [B,S,Nx]
            t3v    = torch.einsum('bsn,snj->bsj', wv_i, A)                    # [B,S,Nx] = A^T (w ⊙ v)
            A_bs   = A.unsqueeze(0).expand(B, -1, -1, -1)                     # [B,S,Nx,Nx]
            w_i    = w_bN[:, None, :, None].expand(B, S, Nx, Nx)              # [B,S,Nx,Nx]

            # terms: scalar-contraction part, cross terms, and dv^2 part (λ-scaled)
            term1 = T_hat.pow(2) * Svv.unsqueeze(-1).unsqueeze(-1)            # [B,S,Nx,Nx]
            λ_    = lam.unsqueeze(-1).unsqueeze(-1)
            term2 = 2.0 * T_hat * (u.unsqueeze(2) * wv_i.unsqueeze(-1)) * λ_  # [B,S,Nx,Nx]
            term3 = 2.0 * T_hat * (y.unsqueeze(-1) * t3v.unsqueeze(2)) * λ_   # [B,S,Nx,Nx]
            λ2_   = (lam * lam).unsqueeze(-1).unsqueeze(-1)
            term4 = λ2_ * (u.pow(2).unsqueeze(2).expand(-1, -1, Nx, -1)) * w_i
            term5 = 2.0 * λ2_ * u.unsqueeze(2) * y.unsqueeze(-1) * w_i * A_bs
            Ajcol2 = torch.einsum('bn,snj,snj->bsj', w_bN, A, A)              # [B,S,Nx]
            term6 = λ2_ * y.pow(2).unsqueeze(-1) * Ajcol2.unsqueeze(2)

            sumN  = term1 + term2 + term3 + term4 + term5 + term6             # [B,S,Nx,Nx]
            diag_K_mat = (M2.unsqueeze(-1).unsqueeze(-1) * sumN).sum(dim=0)   # [S,Nx,Nx]
            diag_K = diag_K_mat[:, tri[0], tri[1]]                             # [S,Lt]

            # --------------------- c-block (if present): ∂∇f/∂c_k --------------------
            # ∂∇f/∂c = - α G λ * ( ∂/∂ν log(G λ) * ∂ν/∂c ) * v
            has_c = (dnudc is not None) and (dnudc.numel() > 0)
            if has_c:
                lnQ    = torch.log(Q)                                          # [B,S]
                psi1   = torch.special.digamma(0.5 * (nu + Nx))                # [S]
                psi0   = torch.special.digamma(0.5 * nu)                       # [S]
                dlogC  = 0.5 * (psi1 - psi0) - 0.5 * Nx / nu                   # [S]
                dlogG  = dlogC.view(1, -1) - 0.5 * lnQ + (beta.view(1, -1) / (nu.view(1, -1) * nu.view(1, -1))) * (r / Q)  # [B,S]
                dlogλ  = (1.0 / (nu + Nx)).view(1, -1) - 1.0 / (nu.view(1, -1) + r)    # [B,S]
                gamma  = (dlogG + dlogλ) * dnudc.view(1, -1)                            # [B,S]
                Svv_c  = (w_bN[:, None, :] * v.pow(2)).sum(dim=-1)                      # [B,S]
                diag_c = torch.einsum('bs,bs->s', M2_l * gamma.pow(2), Svv_c)           # [S]
            else:
                diag_c = None

            # --------------------- pack per segment → (1, S*Pseg) -------------------
            if has_c:
                diag = torch.cat([diag_a[:, None], diag_b, diag_c[:, None], diag_K], dim=1)  # [S, 2+Nx+Lt]
            else:
                diag = torch.cat([diag_a[:, None], diag_b, diag_K], dim=1)                   # [S, 1+Nx+Lt]

            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Input‑Hessian map (∂²f/∂x²) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for input-Hessian map: (J_{∂²f/∂x²,θ} · v)  [B,O,Nx,Nx]/[B,Nx,Nx]
    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        JVP of the input-Hessian map for T_Model:
            H(x) = Σ_s α_s G_s(x) [ A_s(x) · (Sxb_s Sxb_sᵀ) - B_s(x) · Ω_s ],
        where  A = λ(λ + 2/L),  B = λ,  λ = (ν + d)/(ν + q),  L = ν + q,  q = (x-b)ᵀΩ(x-b).

        Given parameter-space tangent v (packed per segment as [a | b(Nx) | c(1) | K_lower(Lt)]),
        returns dH/dθ @ v with shape [B,1,Nx,Nx] (or [B,Nx,Nx] if out_dim is provided).
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha   = cache['alpha']             # [S]
            G       = cache['G']                 # [B,S]
            xb      = cache['xb']                # [B,S,Nx]   (y := x - b)
            Sxb     = cache['Sxb']               # [B,S,Nx]   (v := Ω y)
            A       = cache['A']                 # [S,Nx,Nx]
            A_inv_T = cache['A_inv_T']           # [S,Nx,Nx]
            Omega   = cache['Omega']             # [S,Nx,Nx]
            nu      = cache['nu']                # [S]
            dnudc   = cache.get('dnudc', None)   # [S] (present for T_Model)

            Bsz = G.size(0)
            # Quadratic form q and helpers
            if 'q' in cache: q = cache['q']                                      # [B,S]
            else:             q = cache['r']                                     # [B,S]
            L   = nu.view(1, -1) + q                                             # [B,S]
            lam = (nu.view(1, -1) + Nx) / L                                      # [B,S]
            Acoef = lam * (lam + 2.0 / L)                                        # [B,S]
            Bcoef = lam                                                          # [B,S]

            # Core tensors
            R      = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)                     # [B,S,Nx,Nx]
            OmegaB = Omega.unsqueeze(0)                                          # [1,S,Nx,Nx]
            Tt     = Acoef.unsqueeze(-1).unsqueeze(-1) * R - Bcoef.unsqueeze(-1).unsqueeze(-1) * OmegaB  # [B,S,Nx,Nx]
            factor = alpha.view(1, -1) * G                                       # [B,S]

            # Unpack v in OSTP order
            Pseg   = cache['Pseg']
            v_flat = v.to(G).reshape(-1)
            assert v_flat.numel() == S * Pseg, "incompatible v length"
            v_seg  = v_flat.view(S, Pseg)
            v_a    = v_seg[:, 0]                                                 # [S]
            v_b    = v_seg[:, 1:1+Nx]                                            # [S,Nx]
            has_c  = (Pseg == 2 + Nx + Lt)
            if has_c:
                v_c = v_seg[:, 1+Nx]                                             # [S]
                k_off = 2 + Nx
            else:
                v_c = None
                k_off = 1 + Nx
            v_K    = v_seg[:, k_off:]                                            # [S,Lt]

            # ============================== a-block ===============================
            # δα_k = α_k (v_a_k - <α, v_a>)  ⇒  δH_a = Σ_k α_k v_a_k H_k  - (<α,v_a>) H
            alpha_dot_va = torch.dot(alpha, v_a)                                  # scalar
            t_a1 = torch.einsum('bs,bsij->bij', factor * v_a.view(1, -1), Tt)
            Htot = torch.einsum('bs,bsij->bij', factor, Tt)
            t_a  = t_a1 - alpha_dot_va * Htot                                     # [B,Nx,Nx]

            # ============================== b-block ===============================
            # c_b := <Sxb , v_b>,  vOm := Ω v_b
            c_b  = torch.einsum('bsn,sn->bs', Sxb, v_b)                           # [B,S]
            vOm  = torch.einsum('sij,sj->si', Omega, v_b)                         # [S,Nx]
            # δR_b = -(Ω v_b) Sxbᵀ - Sxb (Ω v_b)ᵀ
            dR_b = ( - torch.einsum('si,bsj->bsij', vOm, Sxb)
                    - torch.einsum('bsi,sj->bsij', Sxb, vOm) )                   # [B,S,Nx,Nx]
            # δA_b = (4A/L)·c_b,   δB_b = (2λ/L)·c_b
            dA_b = (4.0 * Acoef / L) * c_b                                        # [B,S]
            dB_b = (2.0 * lam   / L) * c_b                                        # [B,S]
            # δfactor_b = factor · λ · c_b
            t_b1   = torch.einsum('bs,bsij->bij', (factor * lam * c_b), Tt)
            t_b2_R = torch.einsum('bs,bsij->bij', (factor * dA_b), R)
            t_b2_O = - torch.einsum('bs,sij->bij', (factor * dB_b), Omega)
            t_b3   = torch.einsum('bs,bsij->bij', (factor * Acoef), dR_b)
            t_b    = t_b1 + t_b2_R + t_b2_O + t_b3                                # [B,Nx,Nx]

            # ============================== K-block ===============================
            # δA from v_K (lower-tri)
            dA = torch.zeros_like(A)
            dA[:, tri[0], tri[1]] = v_K                                           # [S,Nx,Nx]

            # dG_K = G ⟨ A^{-T} - λ (y yᵀ) A , δA ⟩
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                            # [B,S,Nx,Nx]
            Tg = A_inv_T.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)
            dG = G * torch.einsum('bsij,sij->bs', Tg, dA)                          # [B,S]

            # δΩ = DO,  dSxb = δΩ y,  δR = dSxb Sxbᵀ + Sxb dSxbᵀ
            At  = A.transpose(-1, -2)
            dAt = dA.transpose(-1, -2)
            DO  = torch.einsum('sik,skj->sij', dA, At) + torch.einsum('sik,skj->sij', A, dAt)   # [S,Nx,Nx]
            dSxb = torch.einsum('sij,bsj->bsi', DO, xb)                                         # [B,S,Nx]
            dR_K = ( torch.einsum('bsi,bsj->bsij', dSxb, Sxb)
                + torch.einsum('bsi,bsj->bsij', Sxb, dSxb) )                                 # [B,S,Nx,Nx]

            # δq_A = ⟨DO , y yᵀ⟩
            dq_A = torch.einsum('sij,bsij->bs', DO, outer)                                      # [B,S]
            # δA_K = (-2A/L) δq_A,   δB_K = (-λ/L) δq_A
            dA_K = (-2.0 * Acoef / L) * dq_A                                                    # [B,S]
            dB_K = (-1.0 * lam   / L) * dq_A                                                    # [B,S]

            # pieces: δfactor (via dG), and shape changes
            t_kG   = torch.einsum('bs,bsij->bij', alpha.view(1, -1) * dG, Tt)
            t_kT_R = torch.einsum('bs,bsij->bij', (factor * dA_K), R)
            t_kT_dR= torch.einsum('bs,bsij->bij', (factor * Acoef), dR_K)
            t_kT_O = - torch.einsum('bs,sij->bij', (factor * dB_K), Omega)
            t_kT_DO= - torch.einsum('bs,sij->bij', (factor * lam), DO)
            t_k    = t_kG + t_kT_R + t_kT_dR + t_kT_O + t_kT_DO                              # [B,Nx,Nx]

            # ============================== c/ν-block ==============================
            if has_c and dnudc is not None and dnudc.numel() > 0:
                # δν per segment from c: δν = σ(c) · v_c
                dnu_s = (dnudc * v_c).view(1, -1).expand(Bsz, -1)                             # [B,S]
                lnQ   = torch.log1p(q / nu.view(1, -1))                                       # [B,S]
                psi1  = torch.special.digamma(0.5 * (nu + Nx))                                 # [S]
                psi0  = torch.special.digamma(0.5 * nu)                                        # [S]
                dlogT_dnu = (0.5 * (psi1 - psi0)).view(1, -1) - (Nx / (2.0 * nu)).view(1, -1) \
                            - 0.5 * lnQ + ( (0.5*(nu + Nx)).view(1, -1) * q ) / ( nu.view(1, -1) * (nu.view(1, -1) + q) )
                # δG_c and δfactor_c
                dG_c  = G * dlogT_dnu * dnu_s                                                  # [B,S]
                t_c1  = torch.einsum('bs,bsij->bij', alpha.view(1, -1) * dG_c, Tt)

                # dλ/dν = (q - d)/L²
                dlam_dnu = (q - Nx) / (L * L)                                                  # [B,S]
                # dA/dν for A = λ² + 2λ/L
                dA_dnu = 2.0 * lam * dlam_dnu + 2.0 * dlam_dnu / L - 2.0 * lam / (L * L)      # [B,S]
                dB_dnu = dlam_dnu                                                              # [B,S]

                t_c2_R = torch.einsum('bs,bsij->bij', factor * (dA_dnu * dnu_s), R)
                t_c2_O = - torch.einsum('bs,sij->bij', factor * (dB_dnu * dnu_s), Omega)
                t_c    = t_c1 + t_c2_R + t_c2_O                                                # [B,Nx,Nx]
            else:
                t_c    = torch.zeros_like(t_a)

            # ============================== combine ================================
            out = t_a + t_b + t_k + t_c
            out = 0.5 * (out + out.transpose(-1, -2))                                         # symmetrize

            if out_dim is not None:
                # single-output model → out_dim must be 0
                assert out_dim == 0, f"T_Model has O=1, but out_dim={out_dim}"
                return out                                                                      # [B,Nx,Nx]
            return out.unsqueeze(1)                                                             # [B,1,Nx,Nx]

    # Param VJP for input-Hessian map: (J_{∂²f/∂x²,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        """
        Vector-Jacobian product with the x-Hessian of T_Model's forward map.

        Given a batch-aligned weight tensor w (one Hessian weight per sample),
        this returns the VJP over the parameter vector θ packed per segment as:
            [ a ,  b (Nx) ,  c (1) ,  K_lower (Lt) ],   Lt = Nx*(Nx+1)//2.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must provide:
            'alpha' [S], 'G' [B,S], 'xb' [B,S,Nx], 'Sxb' [B,S,Nx],
            'Omega' [S,Nx,Nx], 'A' [S,Nx,Nx], 'A_inv_T' [S,Nx,Nx], 'tri',
            'nu' [S], 'beta' [S], 'Q' [B,S], and (optionally) 'dnudc' [S].
        w : torch.Tensor
            Weight over Hessian entries, shape [B,Nx,Nx] or [B,1,Nx,Nx].
        out_dim : int | None
            Present for API symmetry; ignored (single-output model).

        Returns
        -------
        torch.Tensor
            Shape (1, S * (2 + Nx + Lt)), dtype identical to model parameters.
            Packing per segment: [a,  b (Nx),  c (1),  K_lower (Lt)].
        """
        import torch
        with torch.no_grad():
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']               # [S]
            G     = cache['G']                   # [B,S]
            xb    = cache['xb']                  # [B,S,Nx]   (y := x - b)
            Sxb   = cache['Sxb']                 # [B,S,Nx]   (v := Ω y)
            Omega = cache['Omega']               # [S,Nx,Nx]
            A     = cache['A']                   # [S,Nx,Nx]
            AinvT = cache['A_inv_T']             # [S,Nx,Nx]

            nu    = cache['nu']                  # [S]
            beta  = cache['beta']                # [S]
            Q     = cache['Q']                   # [B,S]
            dnudc = cache.get('dnudc', None)     # [S] or None

            B = G.size(0)

            # ----- normalize w to [B,Nx,Nx] ----------------------------------------
            w = w.to(G)
            if w.ndim == 4:
                w = w.view(B, -1, Nx, Nx)[:, 0]  # [B,1,Nx,Nx] -> [B,Nx,Nx]
            w = 0.5 * (w + w.transpose(-1, -2))  # consume only the symmetric part

            # ----- common scalars per (b,s) ----------------------------------------
            q     = cache.get('r', None)
            if q is None:
                q = nu.view(1, -1) * (Q - 1.0)   # since Q = 1 + q/nu
            denom = nu.view(1, -1) + q           # [B,S]

            L     = (nu.view(1, -1) + Nx) / denom          # lam = (nu + d)/(nu + q)     [B,S]
            Msm   = 2.0 / denom                            # M = 2/(nu+q)                [B,S]
            kappa = L * (L + Msm)                          # κ = L(L+M)                  [B,S]

            # derivatives wrt q
            dL_dq   = -L / denom                           # [B,S]
            dM_dq   = -2.0 / (denom * denom)               # [B,S]
            dk_dq   = dL_dq * (2.0 * L + Msm) + L * dM_dq  # [B,S]

            # contractions with w
            wv   = torch.einsum('bnm,bsm->bsn', w, Sxb)               # [B,S,Nx]
            wTv  = torch.einsum('bmn,bsm->bsn', w.transpose(-2, -1), Sxb)
            s1   = (Sxb * wv).sum(dim=-1)                              # [B,S]   vᵀ w v
            s2   = torch.einsum('bnm,smn->bs', w, Omega)               # [B,S]   tr(w Ω)
            M    = w + w.transpose(-2, -1)                             # [B,Nx,Nx]
            Mv   = wv + wTv                                            # [B,S,Nx]
            OmMv = torch.einsum('sij,bsj->bsi', Omega, Mv)             # [B,S,Nx]

            # base scalar contraction with H^0:  cK := κ s1 - L s2
            cK = kappa * s1 - L * s2                                    # [B,S]

            # ========================= a-block ============================
            # ∂/∂a_l 〈w , H〉 = α_l ( 〈w , H_l^0〉 - 〈w , H〉 )
            c0   = G * cK                                               # [B,S]   (no α)
            ctot = torch.einsum('bs,s->b', c0, alpha)                   # [B]
            Ja   = torch.einsum('s,bs->s', alpha, c0 - ctot[:, None])   # [S]

            # ========================= b-block ============================
            # ∂_b L = α G [ ( L*cK - 2 dk/dq * s1 - 2 L s2/(nu+q) ) v  -  κ Ω ( (w+wᵀ) v ) ]
            coeff_v = L * cK - 2.0 * dk_dq * s1 - 2.0 * L * s2 / denom  # [B,S]
            factor  = alpha.view(1, -1) * G                              # [B,S]
            Jb_mat  = factor.unsqueeze(-1) * ( coeff_v.unsqueeze(-1) * Sxb - kappa.unsqueeze(-1) * OmMv )  # [B,S,Nx]
            Jb      = Jb_mat.sum(dim=0)                                  # [S,Nx]

            # ========================= K/A-block ==========================
            # (∂G/∂A) term uses Tmat = A^{-T} - L · y yᵀ A
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                  # [B,S,Nx,Nx]
            Tmat  = AinvT.unsqueeze(0) - L.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A)  # [B,S,Nx,Nx]

            # ∂/∂Ω (κ s1) = κ · ∂s1/∂Ω  + (∂κ/∂q)(∂q/∂Ω)·s1,   with ∂q/∂Ω = y yᵀ
            # ∂/∂Ω (L s2) = L · ∂s2/∂Ω  + (∂L/∂q)(∂q/∂Ω)·s2
            # For the s1/s2 parts (ignoring q-dependence), reuse Gaussian E-term with κ and L scalings.
            uvT   = xb.unsqueeze(-1) * Sxb.unsqueeze(-2)                 # [B,S,Nx,Nx]
            GΩ_s1 = torch.einsum('bsij,bjn->bsin', uvT, M)               # [B,S,Nx,Nx]
            w.transpose(-2, -1)[:, None, :, :].expand(B, S, Nx, Nx)
            Esym  = kappa.unsqueeze(-1).unsqueeze(-1) * (GΩ_s1 + GΩ_s1.transpose(-1, -2)) \
                - L.unsqueeze(-1).unsqueeze(-1)     * (M[:, None, :, :])               # [B,S,Nx,Nx]
            EA    = torch.einsum('bsij,sjk->bsik', Esym, A)                                # [B,S,Nx,Nx]

            # q-dependence of κ and L: extra chain via ∂q/∂A = 2 y yᵀ A
            YYA   = torch.einsum('bsij,sjk->bsik', outer, A)                               # [B,S,Nx,Nx]
            dL_dq = dL_dq                             # [B,S]
            dk_dq = dk_dq                             # [B,S]
            E_q   = 2.0 * ( (dk_dq * s1 - dL_dq * s2).unsqueeze(-1).unsqueeze(-1) * YYA ) # [B,S,Nx,Nx]

            gA    = factor.unsqueeze(-1).unsqueeze(-1) * ( cK.unsqueeze(-1).unsqueeze(-1) * Tmat + EA + E_q )  # [B,S,Nx,Nx]
            JK    = gA[:, :, tri[0], tri[1]].sum(dim=0)                                   # [S,Lt]

            # ========================= c/nu-block =========================
            # ∂_ν L = α G [ (∂logT/∂ν)(κ s1 - L s2) + (∂κ/∂ν)s1 - (∂L/∂ν)s2 ]
            if dnudc is not None and dnudc.numel() > 0:
                lnQ      = torch.log(Q)
                psi1     = torch.special.digamma(0.5 * (nu + Nx))                         # [S]
                psi0     = torch.special.digamma(0.5 * nu)
                dlogT_dν = (0.5 * (psi1 - psi0)) - (Nx / (2.0 * nu))                      # [S]
                dlogT_dν = dlogT_dν.view(1, -1) - 0.5 * lnQ + (beta.view(1, -1) * q) / (nu.view(1, -1) * (nu.view(1, -1) + q))  # [B,S]

                dL_dν    = (q - Nx) / (denom * denom)                                     # [B,S]
                dM_dν    = -2.0 / (denom * denom)                                         # [B,S]
                dk_dν    = dL_dν * (2.0 * L + Msm) + L * dM_dν                            # [B,S]

                gc_bs    = factor * ( dlogT_dν * cK + dk_dν * s1 - dL_dν * s2 )           # [B,S]
                Jc       = (gc_bs.sum(dim=0)) * dnudc.to(G)                                # [S]
            else:
                Jc = torch.zeros(S, dtype=G.dtype, device=G.device)

            # ----- pack to (1, S*Pseg) ----------------------------------------------
            Pseg = 2 + Nx + Lt
            Jseg = torch.cat([Ja[:, None], Jb, Jc[:, None], JK], dim=1)                   # [S, Pseg]
            return Jseg.reshape(1, S * Pseg).to(self.dtype).contiguous()

    # Gauss–Newton/LM Hessian in θ for input-Hessian map: JᵀJ  [O,P,P]/[1,P,P]

    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Jacobian of the input-Hessian map with respect to parameters.

        This uses the existing closed-form Student-t Hessian JVP for each basis
        vector, avoiding a second copy of the very large five-index expression.
        Returns ``[B,1,Nx,Nx,P]`` or ``[B,Nx,Nx,P]`` when ``out_dim`` is selected.
        """
        with torch.no_grad():
            P = int(cache['S']) * int(cache.get('Pseg', 2 + cache['Nx'] + cache['Lt']))
            eye = torch.eye(P, dtype=cache['G'].dtype, device=cache['G'].device)
            cols = [self.grad_grad_analytic_jvp_from_cache(cache, eye[i], out_dim=out_dim) for i in range(P)]
            return torch.stack(cols, dim=-1).to(self.dtype).contiguous()

    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        with torch.no_grad():
            Nx = cache['Nx']; S = cache['S']; Lt = cache['Lt']; tri = cache['tri']
            alpha, G = cache['alpha'], cache['G']
            xb, Sxb = cache['xb'], cache['Sxb']
            A, A_invT, Omega = cache['A'], cache['A_inv_T'], cache['Omega']
            nu, beta = cache['nu'], cache['beta']
            dnudc = cache.get('dnudc', None)
            B = G.size(0); O_proc = 1
            Pseg = (2 + Nx + Lt) if (dnudc is not None and dnudc.numel() > 0) else (1 + Nx + Lt)

            q = cache['r'] if 'r' in cache else (Sxb*xb).sum(-1)
            denom = nu.view(1,-1) + q
            c = (nu + Nx).view(1,-1)
            lam = c / denom
            term_ss = (c * (c + 2.0)) / (denom * denom)

            UU = torch.einsum('bsi,bsj->bsij', Sxb, Sxb)
            T_t = term_ss.unsqueeze(-1).unsqueeze(-1) * UU - lam.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0)
            w = alpha.view(1,-1) * G
            H_mix = torch.einsum('bs,bsij->bij', w, T_t)

            J_H_a = alpha[None, :, None, None] * (G[:, :, None, None] * T_t - H_mix[:, None, :, :])

            u = Sxb
            u_Texp = u.unsqueeze(-2).unsqueeze(-2)
            term1 = u_Texp * (lam.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * T_t.unsqueeze(-1))
            coef_rank = (4.0 * term_ss * lam / c).unsqueeze(-1).unsqueeze(-1)
            coef_om = (-2.0 * lam * lam / c).unsqueeze(-1).unsqueeze(-1)
            term_u2 = u_Texp * ((coef_rank * UU + coef_om * Omega.unsqueeze(0)).unsqueeze(-1))
            Om_mp = Omega.unsqueeze(0).unsqueeze(3)
            Om_pn = Omega.transpose(-2, -1).unsqueeze(0).unsqueeze(2)
            edge2 = -term_ss.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * (Om_mp * u.unsqueeze(2).unsqueeze(-1))
            edge3 = -term_ss.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * (u.unsqueeze(-1).unsqueeze(-1) * Om_pn)
            J_H_b = w.view(B,S,1,1,1) * (term1 + term_u2 + edge2 + edge3)

            Y = xb.unsqueeze(-1) * xb.unsqueeze(-2)
            Z_full = A_invT.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', Y, A)
            Z_low  = Z_full[:, :, tri[0], tri[1]]
            J_A_prod = (w[:, :, None] * Z_low).unsqueeze(-2).unsqueeze(-2) * T_t.unsqueeze(-1)

            AT = A.transpose(-1, -2)
            av = torch.einsum('sji,bsj->bsi', A, xb)
            av_sel = av[:, :, tri[1]]
            A_col_q = A[:, :, tri[1]]
            AT_row_q = AT[:, tri[1], :].permute(0,2,1).contiguous()
            eye = torch.eye(Nx, dtype=A.dtype, device=A.device)
            E_onehot = eye[:, tri[0]]
            s1_t1 = av_sel[..., None, :] * E_onehot[None, None, :, :]
            v_p = xb[:, :, tri[0]]
            s1_t2 = A_col_q.unsqueeze(0) * v_p.unsqueeze(-2)
            s1 = s1_t1 + s1_t2
            s1_uT = s1.unsqueeze(-2) * u[:, :, None, :, None]
            u_s1T = u[:, :, :, None, None] * s1.unsqueeze(-3)

            termE = E_onehot[None, :, None, :] * AT_row_q.unsqueeze(1)
            termF = A_col_q.unsqueeze(2) * E_onehot[None, None, :, :]
            dOm = (termE + termF).unsqueeze(0)

            yv = v_p * av_sel
            dlam_dA = (-2.0 * (lam*lam) / c) * yv
            dss_dA  = (-4.0 * term_ss * lam / c) * yv
            T_dlam = -Omega.unsqueeze(0).unsqueeze(-1) * dlam_dA.unsqueeze(-2).unsqueeze(-2)
            T_dss  = UU.unsqueeze(-1) * dss_dA.unsqueeze(-2).unsqueeze(-2)

            J_A_chain = w.view(B,S,1,1,1) * (term_ss.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * (s1_uT + u_s1T)
                                            - lam.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * dOm
                                            + T_dss + T_dlam)

            J_H_K = J_A_prod + J_A_chain

            if dnudc is not None and dnudc.numel() > 0:
                lnQ = torch.log1p(q / nu.view(1,-1))
                dlogC = 0.5*(torch.digamma(0.5*(nu+Nx)) - torch.digamma(0.5*nu)) - 0.5*Nx/nu
                dlogG_dnu = dlogC.view(1,-1) - 0.5*lnQ + (beta.view(1,-1) * q) / (nu.view(1,-1)*nu.view(1,-1) * (1.0 + q/nu.view(1,-1)))
                dlam_dnu = (q - Nx) / (denom*denom)
                dss_dnu = (2.0*(nu+Nx) + 2.0).view(1,-1) / (denom*denom) - 2.0*((nu+Nx).view(1,-1) * ((nu+Nx).view(1,-1) + 2.0)) / (denom*denom*denom)
                T_dnu = dss_dnu.unsqueeze(-1).unsqueeze(-1) * UU - dlam_dnu.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0)
                J_H_c = (w * (dlogG_dnu * T_t + T_dnu)) * dnudc.view(1,-1)
            else:
                J_H_c = None

            J_a = J_H_a.unsqueeze(1).unsqueeze(-1)
            J_b = J_H_b.unsqueeze(1)
            if J_H_c is not None:
                J_c = J_H_c.unsqueeze(1).unsqueeze(-1)
                J_K = J_H_K.unsqueeze(1)
                J_seg = torch.cat([J_a, J_b, J_c, J_K], dim=-1)
            else:
                J_K = J_H_K.unsqueeze(1)
                J_seg = torch.cat([J_a, J_b, J_K], dim=-1)

            J_flat = J_seg.view(B, O_proc, Nx, Nx, S * Pseg)

            sw = cache.get('sample_weights', None)
            if sw is None:
                w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                    w_bomn = w[:, None, None, None].expand(B, O_proc, Nx, Nx)
                elif w.ndim == 2 and w.size(1)==1:   w_bomn = w[:, :1].unsqueeze(-1).unsqueeze(-1).expand(B,O_proc,Nx,Nx)
                elif w.ndim == 2 and w.size(1)==Nx:  w_bomn = w[:, None, :, None].expand(B, O_proc, Nx, Nx)
                elif w.ndim == 3 and w.size(1)==1 and w.size(2)==Nx: w_bomn = w[:, :1, :].unsqueeze(-1).expand(B,O_proc,Nx,Nx)
                elif w.ndim == 3 and w.size(1)==Nx and w.size(2)==Nx: w_bomn = w[:, None, :, :].expand(B, O_proc, Nx, Nx)
                elif w.ndim == 4 and w.size(1)==O_proc and w.size(2)==Nx and w.size(3)==Nx: w_bomn = w
                else:                                w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)

            H = torch.einsum('bomn, bomni, bomnj -> oij', w_bomn, J_flat, J_flat)
            return H.to(self.dtype)

    # Diagonal of Gauss–Newton/LM Hessian in θ for input-Hessian map  [O,P]/[1,P]
    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss–Newton / LM Hessian for the **Hessian model** of T_Model.
        Output packing per segment: [a_logit | b (Nx) | c (1, if present) | K_lower (Lt)].

        Returns
        -------
        torch.Tensor
            (1, S*Pseg), dtype == model dtype, where Pseg = (2 + Nx + Lt) if c present else (1 + Nx + Lt).
        """
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            # ---- unpack ----------------------------------------------------------
            Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']             # [S]
            G     = cache['G']                 # [B,S]   component T-density factors (already includes |A| etc.)
            xb    = cache['xb']                # [B,S,Nx]
            s     = cache['Sxb']               # [B,S,Nx]  s := Ω (x-b)
            A      = cache['A']                # [S,Nx,Nx]
            A_invT = cache['A_inv_T']          # [S,Nx,Nx]
            Omega  = cache['Omega']            # [S,Nx,Nx]
            nu     = cache['nu']               # [S]
            dnudc  = cache.get('dnudc', None)  # [S] or tensor with numel()==0

            B = G.size(0)
            has_c = (dnudc is not None) and (dnudc.numel() > 0)
            Pseg  = (2 + Nx + Lt) if has_c else (1 + Nx + Lt)

            # ---- weights → w[b,i,j] ---------------------------------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_bij = G.new_ones(B, Nx, Nx)
            else:
                w = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if   w.ndim == 1:                          # [B]
                    w_bij = w[:, None, None].expand(B, Nx, Nx)
                elif w.ndim == 2:
                    if   w.size(1) == 1:                   # [B,1]
                        w_bij = w[:, :1].expand(B, 1).unsqueeze(-1).unsqueeze(-1).expand(B, Nx, Nx)
                    elif w.size(1) == Nx:                  # [B,Nx] → broadcast along j
                        w_bij = w[:, :, None].expand(B, Nx, Nx)
                    else:
                        w_bij = G.new_ones(B, Nx, Nx)
                elif w.ndim == 3:
                    if   w.shape == (B, Nx, Nx):           # [B,Nx,Nx]
                        w_bij = w
                    elif w.size(1) == 1 and w.size(2) == Nx:   # [B,1,Nx]
                        w_bij = w[:, 0, :][:, None, :].expand(B, Nx, Nx)
                    elif w.size(1) == Nx and w.size(2) == 1:   # [B,Nx,1]
                        w_bij = w[:, :, 0][:, :, None].expand(B, Nx, Nx)
                    else:
                        w_bij = G.new_ones(B, Nx, Nx)
                else:
                    w_bij = G.new_ones(B, Nx, Nx)

            # ---- common Student‑t intermediates ---------------------------------
            # q, den, λ, R, mixture component kernel C = R s sᵀ − λ Ω
            q   = cache.get('q', cache.get('r', (xb * s).sum(-1)))       # [B,S]
            den = nu.view(1, -1) + q                                     # [B,S]
            inv_den  = 1.0 / den
            inv_den2 = inv_den * inv_den

            lam  = (nu.view(1, -1) + Nx) * inv_den                       # [B,S]
            R    = lam * lam + 2.0 * lam * inv_den                       # [B,S]

            ssT  = torch.einsum('bsi,bsj->bsij', s, s)                   # [B,S,Nx,Nx]
            C    = R.unsqueeze(-1).unsqueeze(-1) * ssT \
                - lam.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0)  # [B,S,Nx,Nx]

            # component contribution and mixture Hessian
            H_comp = G.unsqueeze(-1).unsqueeze(-1) * C                    # [B,S,Nx,Nx]
            H_mix  = torch.einsum('s,bsij->bij', alpha, H_comp)           # [B,Nx,Nx]

            # α·G factor reused
            αG = alpha.view(1, -1) * G                                    # [B,S]

            # ======================================================================
            # a-block: ∂H/∂a_logit_s = α_s [ H_comp_s − H_mix ]
            # ======================================================================
            dH_da  = alpha.view(1, S, 1, 1) * (H_comp - H_mix.view(B, 1, Nx, Nx))  # [B,S,Nx,Nx]
            diag_a = (w_bij.view(B, 1, Nx, Nx) * dH_da.pow(2)).sum(dim=(0, 2, 3))  # [S]

            # ======================================================================
            # b-block: per p, using product rule on F*C with
            #   F = αG, F'_p = αG * λ * s_p,
            #   dC/db_p = (dR/db_p) ssT + R ( -Ω[:,p] sᵀ - s Ω[p,·] ) - (dλ/db_p) Ω
            # with
            #   dλ/db_p = 2 λ s_p / den,   dR/db_p = 4 λ² s_p / den + 8 λ s_p / den².
            # ======================================================================
            diag_b = G.new_zeros(S, Nx)
            C_b    = C  # [B,S,Nx,Nx] reused

            chunk_p = max(1, 32768 // max(1, Nx * Nx))
            for p0 in range(0, Nx, chunk_p):
                p1   = min(Nx, p0 + chunk_p)
                p1 - p0

                s_p  = s[:, :, p0:p1]                                      # [B,S,P]
                Fp   = αG                                                   # [B,S]
                Fp_prime = Fp * lam * s_p                                   # [B,S,P]

                dlam_db = 2.0 * lam * s_p * inv_den                         # [B,S,P]
                dR_db   = (4.0 * lam * lam) * s_p * inv_den + \
                        (8.0 * lam) * s_p * inv_den2                      # [B,S,P]

                # pieces of dC/db_p
                term1 = dR_db.unsqueeze(-1).unsqueeze(-1) * ssT.unsqueeze(-1)          # [B,S,Nx,Nx,P]
                Om_col = Omega[:, :, p0:p1]                                            # [S,Nx,P]
                Om_row = Omega[:, p0:p1, :]                                            # [S,P,Nx]
                term2a = - (R.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)) * \
                        torch.einsum('sip,bsj->bsijp', Om_col, s)                     # [B,S,Nx,Nx,P]
                term2b = - (R.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)) * \
                        torch.einsum('bsi,spj->bsijp', s, Om_row)                     # [B,S,Nx,Nx,P]
                term3  = - torch.einsum('bsp,sij->bsijp', dlam_db, Omega)              # [B,S,Nx,Nx,P]
                dC_db  = term1 + term2a + term2b + term3                               # [B,S,Nx,Nx,P]

                termG = Fp_prime.unsqueeze(-1).unsqueeze(-1) * C_b.unsqueeze(-1)       # [B,S,Nx,Nx,P]
                termC = Fp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * dC_db           # [B,S,Nx,Nx,P]
                dH_db_chunk = termG + termC                                            # [B,S,Nx,Nx,P]

                diag_b[:, p0:p1] = (w_bij.view(B,1,Nx,Nx,1) * dH_db_chunk.pow(2)).sum(dim=(0,2,3))

            # ======================================================================
            # c-block (ν) if present:
            #   dH/dc = F_c' * C + F * (∂C/∂ν) * dν/dc
            #   F_c' = (αG) * (∂log T/∂ν) * dν/dc
            #   ∂C/∂ν = (∂R/∂ν) ssT - (∂λ/∂ν) Ω,
            #   ∂λ/∂ν = (q - d) / den²,
            #   ∂R/∂ν = 2λ ∂λ/∂ν + 2(∂λ/∂ν)/den - 2λ/den².
            # ======================================================================
            if has_c:
                psi1 = torch.special.digamma(0.5 * (nu + Nx))              # [S]
                psi0 = torch.special.digamma(0.5 * nu)                     # [S]
                beta = cache['beta']                                       # [S]
                lnQ  = cache.get('log_r', torch.log1p(q / nu.view(1, -1))) # [B,S]

                dlogT_dnu = (0.5 * (psi1 - psi0)) - (Nx / (2.0 * nu))      # [S]
                dlogT_dnu = dlogT_dnu.view(1, -1) - 0.5 * lnQ + \
                            (beta.view(1, -1) * q) / (nu.view(1, -1) * den) # [B,S]

                dlam_dnu = (q - Nx) * inv_den2                             # [B,S]
                dR_dnu   = 2.0 * lam * dlam_dnu + 2.0 * dlam_dnu * inv_den - 2.0 * lam * inv_den2  # [B,S]

                dnu_dc = dnudc.view(1, -1)                                 # [1,S]

                F_cprime = αG * dlogT_dnu * dnu_dc                         # [B,S]
                dC_dnu   = dR_dnu.unsqueeze(-1).unsqueeze(-1) * ssT \
                        - dlam_dnu.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0)  # [B,S,Nx,Nx]

                dH_dc = F_cprime.unsqueeze(-1).unsqueeze(-1) * C \
                    + (αG * dnu_dc).unsqueeze(-1).unsqueeze(-1) * dC_dnu            # [B,S,Nx,Nx]

                diag_c = (w_bij.view(B,1,Nx,Nx) * dH_dc.pow(2)).sum(dim=(0,2,3))       # [S]
            else:
                diag_c = None

            # ======================================================================
            # K-block (lower-tri of A), chunked:
            #   dH/dA_{pq} = (αG T_{pq}) C
            #                + αG [ (∂R/∂A_{pq}) ssT + R δZ  − (∂λ/∂A_{pq}) Ω  − λ δΩ ]
            # with
            #   ∂λ/∂A_{pq} = − (λ/den) δq,   ∂R/∂A_{pq} = ( −2λ²/den − 4λ/den² ) δq,
            #   δq = yᵀ (δΩ) y,  δZ = (δΩ y) sᵀ + s (δΩ y)ᵀ,
            #   δΩ_{ij} = [i==p] A_{jq} + [j==p] A_{iq}  for lower-tri (p≥q).
            # ======================================================================
            diag_K = G.new_zeros(S, Lt)

            Tmat = A_invT.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * \
                torch.einsum('bsij,sjk->bsik', xb.unsqueeze(-1) * xb.unsqueeze(-2), A)  # [B,S,Nx,Nx]

            p_all, q_all = tri[0], tri[1]
            chunk_k = max(1, 32768 // max(1, Nx * Nx))
            for t0 in range(0, Lt, chunk_k):
                t1    = min(Lt, t0 + chunk_k)
                t1 - t0
                p_idx = p_all[t0:t1]                                   # [Tn]
                q_idx = q_all[t0:t1]                                   # [Tn]

                Ei = F.one_hot(p_idx, num_classes=Nx).to(G.dtype).t()  # [Nx,Tn]
                Ej = Ei

                A_colq = A[:, :, q_idx]                                # [S,Nx,Tn]
                A_rowq = A[:, :, q_idx]                                # [S,Nx,Tn]

                dΩ1 = torch.einsum('ip,sjp->sijp', Ei, A_colq)         # [S,Nx,Nx,Tn]
                dΩ2 = torch.einsum('sip,jp->sijp', A_rowq, Ej)         # [S,Nx,Nx,Tn]
                dΩ  = dΩ1 + dΩ2                                        # [S,Nx,Nx,Tn]

                dΩ_xb = torch.einsum('sijt,bsj->bsit', dΩ, xb)         # [B,S,Nx,Tn]
                δq    = torch.einsum('bsi,bsit->bst', xb, dΩ_xb)       # [B,S,Tn]

                T_pq  = Tmat[:, :, p_idx, q_idx]                       # [B,S,Tn]

                dlam_dK = - lam.unsqueeze(-1) * inv_den.unsqueeze(-1) * δq                      # [B,S,Tn]
                dR_dK   = (-2.0 * lam * lam).unsqueeze(-1) * inv_den.unsqueeze(-1) * δq \
                        + (-4.0 * lam).unsqueeze(-1) * (inv_den2.unsqueeze(-1)) * δq           # [B,S,Tn]

                # δZ = (δΩ xb) sᵀ + s (δΩ xb)ᵀ
                δZ1 = torch.einsum('bsit,bsj->bsijt', dΩ_xb, s)         # [B,S,Nx,Nx,Tn]
                δZ2 = torch.einsum('bsi,bsjt->bsijt', s, dΩ_xb)         # [B,S,Nx,Nx,Tn]
                δZ  = δZ1 + δZ2

                # term from F' = αG T_pq
                termG = (αG.unsqueeze(-1) * T_pq).unsqueeze(-1).unsqueeze(-1) * C.unsqueeze(-1)  # [B,S,Nx,Nx,Tn]

                # core derivative terms
                part_ss = dR_dK.unsqueeze(-1).unsqueeze(-1) * ssT.unsqueeze(-1)                 # [B,S,Nx,Nx,Tn]
                part_Z  = R.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * δZ                      # [B,S,Nx,Nx,Tn]
                part_Om = - dlam_dK.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0).unsqueeze(-1)  # [B,S,Nx,Nx,Tn]
                part_dΩ = - lam.unsqueeze(-1).unsqueeze(-1) * dΩ.unsqueeze(0)                   # [B,S,Nx,Nx,Tn]

                termC = αG.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * (part_ss + part_Z + part_Om + part_dΩ)

                dH_dK_chunk = termG + termC                                                     # [B,S,Nx,Nx,Tn]
                diag_K[:, t0:t1] = (w_bij.view(B,1,Nx,Nx,1) * dH_dK_chunk.pow(2)).sum(dim=(0,2,3))

            # ---- pack OSTP -> (1, S*Pseg) ----------------------------------------
            if has_c:
                diag = torch.cat([diag_a[:, None], diag_b, diag_c[:, None], diag_K], dim=1)  # [S, 2+Nx+Lt]
            else:
                diag = torch.cat([diag_a[:, None], diag_b, diag_K], dim=1)                   # [S, 1+Nx+Lt]

            return diag.view(1, S * Pseg).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Laplacian / trace(∂²f/∂x²) family (Note: grad_grad_trace == Laplacian):
    # ------------------------------------------------------------------

    # Laplacian (trace of input Hessian) of f from cache: tr_x(∂²f/∂x²)  [B,O]/[B]
    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        """
        Laplacian Δf(x) = tr[∇_x^2 f(x)] for the Student‑t mixture (single output).

        Uses cached tensors:
            'alpha' [S], 'G' [B,S], 'Sxb' [B,S,Nx], 'Omega' [S,Nx,Nx], 'nu' [S],
            and either 'Q' [B,S] (preferred) or 'q'/'r' [B,S].

        Returns
        -------
        torch.Tensor
            (B,1) if out_dim is None, else (B,).
        """
        with torch.no_grad():
            Nx     = cache['Nx']
            alpha  = cache['alpha']          # [S]
            G      = cache['G']              # [B,S]   (Student‑t kernel per seg)
            Sxb    = cache['Sxb']            # [B,S,Nx] = Ω (x-b)
            Omega  = cache['Omega']          # [S,Nx,Nx]
            nu     = cache['nu']             # [S]
            G.size(0)

            # ||Ω(x-b)||^2 per (b,s)
            norm_Sxb2 = (Sxb * Sxb).sum(dim=-1)                           # [B,S]

            # tr(Ω) per segment
            tr_Omega = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1)       # [S]

            # Prefer Q=1+q/nu if available; otherwise use q (or r) directly
            if 'Q' in cache:
                Q   = cache['Q']                                          # [B,S]
                inv_nuQ = 1.0 / (nu.view(1, -1) * Q)                      # [B,S] = 1/(ν+q)
                lam = ((nu + Nx) / nu).view(1, -1) / Q                    # [B,S] = (ν+d)/ν * 1/Q
                chi = lam + 2.0 * inv_nuQ                                 # [B,S] = λ + 2/(ν+q)
            else:
                q = cache['q'] if 'q' in cache else cache['r']            # [B,S]
                denom = nu.view(1, -1) + q                                 # [B,S] = ν+q
                lam = (nu.view(1, -1) + Nx) / denom                        # [B,S]
                chi = lam + 2.0 / denom                                    # [B,S]

            factor = alpha.view(1, -1) * G                                 # [B,S]

            # Δf = Σ_s ( α G [ (λ^2 + 2λ/(ν+q)) ||Sxb||^2 - λ tr(Ω) ] )
            rank_term = (factor * (lam * chi)) * norm_Sxb2                 # [B,S]
            iso_term  = (factor * lam) * tr_Omega.view(1, -1)              # [B,S]
            L = (rank_term - iso_term).sum(dim=1)                           # [B]

            L = L.unsqueeze(1).to(self.dtype).contiguous()                  # [B,1]
            return L if out_dim is None else L[:, 0]


    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Jacobian of the Laplacian map with respect to parameters.

        Returns ``[B,1,P]`` or ``[B,P]`` when ``out_dim`` is selected.
        """
        with torch.no_grad():
            P = int(cache['S']) * int(cache.get('Pseg', 2 + cache['Nx'] + cache['Lt']))
            eye = torch.eye(P, dtype=cache['G'].dtype, device=cache['G'].device)
            cols = [self.grad_grad_trace_analytic_jvp_from_cache(cache, eye[i], out_dim=out_dim) for i in range(P)]
            return torch.stack(cols, dim=-1).to(self.dtype).contiguous()

    # Param JVP for Laplacian: (J_{tr H,θ} · v)  [B,O]/[B]
    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian–vector product for the Laplacian (trace of the input Hessian).

        Mirrors P_Model:
        * Calls grad_grad_analytic_jvp_from_cache(cache, v, out_dim)
        * Accepts either (B,Nx,Nx) or (B,1,Nx,Nx)
        * Returns (B,) when out_dim is int, or (B,1) when out_dim is None
        """
        Hv = self.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=out_dim)
        if Hv.dim() == 3:          # (B, Nx, Nx)
            return Hv.diagonal(dim1=-2, dim2=-1).sum(-1)        # (B,)
        elif Hv.dim() == 4:        # (B, 1, Nx, Nx)
            return Hv.diagonal(dim1=-2, dim2=-1).sum(-1)        # (B,1)
        else:
            raise RuntimeError("Unexpected shape from grad_grad_analytic_jvp_from_cache")

    # Param VJP for Laplacian: (J_{tr H,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_trace_analytic_vjp_from_cache(self, cache, a, out_dim=None):
        Nx = cache["Nx"]
        a2d = a if a.dim() == 2 else a.unsqueeze(-1)
        I = torch.eye(Nx, dtype=a2d.dtype, device=a2d.device)
        W = a2d[..., None, None] * I
        return self.grad_grad_analytic_vjp_from_cache(cache, W.squeeze(1), out_dim=out_dim)

    # Gauss–Newton/LM Hessian in θ for Laplacian: J_{tr H,θ}ᵀ J_{tr H,θ}  [O,P,P]/[1,P,P]
    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Gauss-Newton Hessian for the Laplacian (trace of ∇_x^2 f) under the Student‑t mixture.
        Packing per segment: [a, b (Nx), c (1), K_lower (Lt)] with Pseg = 2 + Nx + Lt
        (if c is absent, Pseg = 1 + Nx + Lt). Returns shape (1, S*Pseg, S*Pseg).
        """
        with torch.no_grad():
            Nx, S, _Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha  = cache['alpha']               # [S]
            G      = cache['G']                   # [B,S]   (Student‑t kernel per segment)
            xb     = cache['xb']                  # [B,S,Nx]
            Sxb    = cache['Sxb']                 # [B,S,Nx]  v := Ω (x-b)
            A      = cache['A']                   # [S,Nx,Nx]
            A_invT = cache['A_inv_T']             # [S,Nx,Nx]
            Omega  = cache['Omega']               # [S,Nx,Nx]

            nu     = cache['nu']                  # [S]
            beta   = cache['beta']                # [S]
            dnudc  = cache.get('dnudc', None)     # [S] or None

            B = G.size(0)
            O_tot = cache.get('O', 1)
            # q and Q (robust to caches that stored 'r' instead of 'q')
            q = cache.get('q', cache.get('r'))    # [B,S]
            if 'Q' in cache:
                Q   = cache['Q']                  # [B,S]
                denom = nu.view(1, -1) + q        # [B,S]
            else:
                denom = nu.view(1, -1) + q
                Q     = 1.0 + q / nu.view(1, -1)

            # --- Student‑t coefficients ---------------------------------------
            # lam = (nu + Nx)/(nu + q), tau = 2/(nu + q)
            lam = (nu.view(1, -1) + Nx) / denom          # [B,S]
            tau = 2.0 / denom                            # [B,S]
            v2  = (Sxb * Sxb).sum(dim=-1)                # [B,S]
            trO = Omega.diagonal(dim1=-2, dim2=-1).sum(-1).view(1, -1)  # [1,S]

            # F = (lam + tau) * ||v||^2 - tr(Ω)
            F    = (lam + tau) * v2 - trO                # [B,S]
            # zeta = lam * F  (so ΔT = G * zeta)
            zeta = lam * F                                # [B,S]

            # mixture Laplacian: L = Σ_s α_s G_s zeta_s
            L = torch.einsum('s,bs->b', alpha, G * zeta).unsqueeze(-1)   # [B,1]

            # ===================== Jacobian blocks wrt parameters =====================
            # a-block (softmax logits): ∂L/∂a_k = α_k ( G_k zeta_k - L )
            J_a = alpha * (G * zeta - L)                                 # [B,S]

            # b-block:
            # g_b = α G [ lam^2 F v + (k1 F + lam*(k1+k2) v2) v - 2 lam (lam+tau) Ω v ],
            # where v := Sxb, c1 := (nu + Nx), k1 := 2 lam^2 / c1, k2 := 4 lam^2 / c1^2.
            c1  = (nu + Nx).view(1, -1)                                   # [1,S]
            lam2 = lam * lam
            k1  = 2.0 * lam2 / c1
            k2  = 4.0 * lam2 / (c1 * c1)

            term1_v = (lam2 * F).unsqueeze(-1) * Sxb                      # [B,S,Nx]
            termV_s = (k1 * F + lam * (k1 + k2) * v2).unsqueeze(-1)       # [B,S,1]
            termV   = termV_s * Sxb                                       # [B,S,Nx]

            OSxb = torch.einsum('sij,bsj->bsi', Omega, Sxb)               # [B,S,Nx]
            termO = -2.0 * (lam * (lam + tau)).unsqueeze(-1) * OSxb       # [B,S,Nx]

            factor = alpha.view(1, -1) * G                                # [B,S]
            J_b    = factor.unsqueeze(-1) * (term1_v + termV + termO)     # [B,S,Nx]

            # K/A-block:
            # ∂(G zeta)/∂A = G [ zeta T + 2 lam(lam+tau)(ΩX + XΩ)A - 2 lam A + 2 Cq X A ],
            # with T = A^{-T} - lam X A,  X = (x-b)(x-b)^T,
            # Cq = (∂ζ/∂q) = -lam^2/c1 * F + lam*( -lam^2/c1 - 2 lam^2/c1^2 ) * v2.
            outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)                                   # X: [B,S,Nx,Nx]
            Tmat  = A_invT.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum('bsij,sjk->bsik', outer, A)                              # [B,S,Nx,Nx]

            GQ_1  = torch.einsum('sij,bsjk->bsik', Omega, outer)                          # [B,S,Nx,Nx] = ΩX
            GQ_2  = torch.einsum('bsij,sjk->bsik', outer, Omega)                          # [B,S,Nx,Nx] = XΩ
            GQsum = GQ_1 + GQ_2                                                           # [B,S,Nx,Nx]

            Cq = - (lam2 / c1) * F + lam * ( -lam2 / c1 - 2.0 * lam2 / (c1 * c1) ) * v2   # [B,S]

            T_term  = zeta.unsqueeze(-1).unsqueeze(-1) * Tmat                              # [B,S,Nx,Nx]
            Q_term  = 2.0 * (lam * (lam + tau)).unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum('bsij,sjk->bsik', GQsum, A)                             # [B,S,Nx,Nx]
            tr_term = -2.0 * lam.unsqueeze(-1).unsqueeze(-1) * A.unsqueeze(0)             # [B,S,Nx,Nx]
            dq_term = 2.0 * Cq.unsqueeze(-1).unsqueeze(-1) * \
                    torch.einsum('bsij,sjk->bsik', outer, A)                             # [B,S,Nx,Nx]

            J_K_full = factor.view(B, S, 1, 1) * (T_term + Q_term + tr_term + dq_term)    # [B,S,Nx,Nx]
            J_K      = J_K_full[:, :, tri[0], tri[1]]                                      # [B,S,Lt]

            # c/nu-block (if present):
            # ∂(G zeta)/∂ν = G [ (∂logT/∂ν) ζ + (∂lam/∂ν) F + lam (∂lam/∂ν + ∂tau/∂ν) v2 ]
            if dnudc is not None and dnudc.numel() > 0:
                denom2    = denom * denom                                                 # [B,S]
                dlam_dnu  = (q - Nx) / denom2                                             # [B,S]
                dtau_dnu  = -2.0 / denom2                                                 # [B,S]

                psi1 = torch.special.digamma(0.5 * (nu + Nx))                              # [S]
                psi0 = torch.special.digamma(0.5 * nu)                                     # [S]
                # dlogT/dnu (per (B,S)):
                dlogT_dnu = (0.5 * (psi1 - psi0)).view(1, -1) - (Nx / (2.0 * nu)).view(1, -1) \
                            - 0.5 * torch.log(Q) + (beta.view(1, -1) * q) / (nu.view(1, -1) * (nu.view(1, -1) + q))

                dzet_dnu = dlam_dnu * F + lam * (dlam_dnu + dtau_dnu) * v2                # [B,S]
                J_c = (factor * (dlogT_dnu * zeta + dzet_dnu)) * dnudc.view(1, -1)        # [B,S]
                # pack OSTP: [a | b | c | K]
                J_seg  = torch.cat([J_a.unsqueeze(-1), J_b, J_c.unsqueeze(-1), J_K], dim=2)  # [B,S, 2+Nx+Lt]
            else:
                # no c-parameters: pack [a | b | K]
                J_seg  = torch.cat([J_a.unsqueeze(-1), J_b, J_K], dim=2)                  # [B,S, 1+Nx+Lt]

            # flatten to (B,1,P)
            Pseg  = cache['Pseg']
            J_flat = J_seg.view(B, 1, S * Pseg)                                            # [B,1,P]

            # ===================== accumulate H = Σ_b w · JᵀJ ==========================
            w = cache.get('sample_weights')
            if w is None:
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)                           # [1,P,P]
            else:
                w = torch.as_tensor(w, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                        w_eff = w[:, None]                # [B,1]
                elif w.ndim == 2 and w.size(1) == O_tot: w_eff = w[:, :1]                  # [B,1]
                else:                                    w_eff = w                          # assume [B,1] or [B,O]
                H = torch.einsum('by,byi,byj->yij', w_eff, J_flat, J_flat)                 # [1,P,P]

            return H.to(self.dtype).contiguous()

    # Diagonal of Gauss–Newton/LM Hessian in θ for Laplacian  [O,P]/[1,P]
    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian for the **Hessian trace** (Laplacian)
        of the T_Model, re-using tensors prefetched in `build_cache`.

        Packing per segment (Pseg = 2 + Nx + Lt):
            [ a_logit , b (Nx) , c (1) , K_lower (Lt) ].

        Returns
        -------
        torch.Tensor
            (1, S*Pseg) with dtype matching model parameters.
        """
        import torch
        with torch.no_grad():
            # ----- shapes & cache ----------------------------------------------------
            Nx, S, _Lt = cache['Nx'], cache['S'], cache['Lt']
            tri       = cache['tri']

            alpha = cache['alpha']             # [S]
            G     = cache['G']                 # [B,S]
            cache['f']                 # [B,1] (not used directly below)
            xb    = cache['xb']                # [B,S,Nx]
            Sxb   = cache['Sxb']               # [B,S,Nx]  v := Ω (x-b)
            A      = cache['A']                # [S,Nx,Nx]
            A_invT = cache['A_inv_T']          # [S,Nx,Nx]
            Omega  = cache['Omega']            # [S,Nx,Nx]
            nu     = cache['nu']               # [S]
            beta   = cache['beta']             # [S]
            B      = G.size(0)

            # ----- sample weights → [B] ---------------------------------------------
            w_raw = cache.get('sample_weights', None)
            if w_raw is None:
                w_b = G.new_ones(B)
            else:
                w = torch.as_tensor(w_raw, device=G.device, dtype=G.dtype)
                if   w.ndim == 1:            w_b = w
                elif w.ndim == 2:            w_b = w.squeeze(-1) if w.size(1)==1 else w.mean(dim=1)
                else:                         w_b = w.view(B, -1).mean(dim=1)

            # ----- per-sample intermediates -----------------------------------------
            # q = (x-b)^T Ω (x-b)   ;   t = ν + q
            q  = cache['q'] if 'q' in cache else (Sxb * xb).sum(dim=-1)        # [B,S]
            t  = nu.view(1, -1) + q                                            # [B,S]

            # λ = (ν + d) / (ν + q), χ = λ + 2/t,  c1 = λχ = λ^2 + 2λ/t, c2 = λ
            lam  = (nu + Nx).view(1, -1) / t                                   # [B,S]
            lam + 2.0 / t                                               # [B,S]
            c1   = lam*lam + 2.0*lam/t                                         # [B,S]
            c2   = lam                                                         # [B,S]

            # v := Ω (x-b),  u := ||v||^2,  trΩ
            v    = Sxb                                                         # [B,S,Nx]
            u    = (v * v).sum(dim=-1)                                         # [B,S]
            trO  = Omega.diagonal(dim1=-2, dim2=-1).sum(dim=-1)                # [S]

            # Laplacian per component:  L = c1·u  -  c2·trΩ
            L    = c1 * u  -  c2 * trO.view(1, -1)                             # [B,S]

            # total per-sample Laplacian value: T = Σ_s α_s G_s L_s
            uGL  = G * L                                                       # [B,S]
            Ttot = torch.einsum('s,bs->b', alpha, uGL)                         # [B]

            # common factor: α ⊙ G
            factor = alpha.view(1, -1) * G                                     # [B,S]

            # ----- a-block: ∂T/∂a_k = α_k ( G_k L_k - T ) --------------------------
            da = alpha.view(1, -1) * (uGL - Ttot.view(B, 1))                   # [B,S]
            diag_a = torch.einsum('b,bs->s', w_b, da.pow(2))                   # [S]

            # ----- helpers for b- and K- blocks ------------------------------------
            # S2xb = Ω v,  X = (x-b)(x-b)^T,  A as (B,S,...) where needed
            S2xb = torch.einsum('sij,bsj->bsi', Omega, v)                      # [B,S,Nx]
            X    = xb.unsqueeze(-1) * xb.unsqueeze(-2)                         # [B,S,Nx,Nx]
            A_b  = A.unsqueeze(0)                                              # [B,S,Nx,Nx]

            # derivatives wrt t (for ∂L/∂θ terms):
            # dλ/dt = -λ/t,  d(c1)/dt = -2λ^2/t - 4λ/t^2
            dlam_dt = - lam / t                                                # [B,S]
            dc1_dt  = - 2.0*(lam*lam)/t - 4.0*lam/(t*t)                        # [B,S]

            # D_A := 2 [ u·(dc1/dt) - trΩ·(dλ/dt) ]   (used in both b and K blocks)
            D_A = 2.0 * (u * dc1_dt - trO.view(1, -1) * dlam_dt)               # [B,S]

            # ----- b-block ----------------------------------------------------------
            # ∂T/∂b_k = α G [ L·(∂log G/∂b) + ∂L/∂b ],
            # with ∂log G/∂b = λ v  and  ∂L/∂b = -2 c1 Ω v  + ( -D_A ) v
            gb = factor.unsqueeze(-1) * ( ( (L*lam - D_A).unsqueeze(-1) * v ) - 2.0*c1.unsqueeze(-1) * S2xb )  # [B,S,Nx]
            diag_b = torch.einsum('b,bsn->sn', w_b, gb.pow(2))                 # [S,Nx]

            # ----- K/A-block --------------------------------------------------------
            # ∂T/∂A = α G { L [A^{-T} - λ X A]  +  2 c1 (ΩX+XΩ) A  - 2 c2 A  +  D_A X A }
            Tmat   = A_invT.unsqueeze(0) - lam.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', X, A)   # [B,S,Nx,Nx]
            Z1     = torch.einsum('sij,bsjk->bsik', Omega, X)                  # [B,S,Nx,Nx] = ΩX
            Z2     = torch.einsum('bsij,sjk->bsik', X, Omega)                  # [B,S,Nx,Nx] = XΩ
            ZA     = torch.einsum('bsij,sjk->bsik', (Z1 + Z2), A)              # [B,S,Nx,Nx]
            gK_mat = factor.view(B,S,1,1) * ( L.view(B,S,1,1)*Tmat
                                            + 2.0*c1.view(B,S,1,1)*ZA
                                            - 2.0*c2.view(B,S,1,1)*A_b
                                            + D_A.view(B,S,1,1)*torch.einsum('bsij,sjk->bsik', X, A) )
            gK_lt  = gK_mat[:, :, tri[0], tri[1]]                               # [B,S,Lt]
            diag_K = torch.einsum('b,bsl->sl', w_b, gK_lt.pow(2))               # [S,Lt]

            # ----- c/ν-block (when present) ----------------------------------------
            dnudc = cache.get('dnudc', None)
            if dnudc is not None and dnudc.numel() > 0:
                # d log G / d ν
                lnQ   = torch.log1p(q / nu.view(1, -1))                         # [B,S]
                dlogC = 0.5*(torch.special.digamma(0.5*(nu + Nx)) - torch.special.digamma(0.5*nu)) - 0.5*Nx/nu  # [S]
                dlogG = dlogC.view(1, -1) - 0.5*lnQ + (beta.view(1, -1) / (nu.view(1, -1)*nu.view(1, -1))) * (q / (1.0 + q/nu.view(1, -1)))  # [B,S]

                # dL/dν = (dc1/dν) u - (dλ/dν) trΩ, with
                # dλ/dν = (q - d) / t^2,  dc1/dν = 2λ·dλ/dν + 2(dλ/dν)/t - 2λ/t^2
                dlam_dnu = (q - Nx) / (t * t)                                   # [B,S]
                dc1_dnu  = 2.0*lam*dlam_dnu + 2.0*(dlam_dnu / t) - 2.0*lam/(t*t)
                dL_dnu   = dc1_dnu * u - dlam_dnu * trO.view(1, -1)             # [B,S]

                gc = (alpha.view(1, -1) * ( uGL * dlogG + G * dL_dnu )) * dnudc.view(1, -1)  # [B,S]
                diag_c = torch.einsum('b,bs->s', w_b, gc.pow(2))                 # [S]
                diag = torch.cat([diag_a[:, None], diag_b, diag_c[:, None], diag_K], dim=1)   # [S, 2+Nx+Lt]
            else:
                diag = torch.cat([diag_a[:, None], diag_b, diag_K], dim=1)       # [S, 1+Nx+Lt]

            return diag.view(1, -1).to(self.dtype).contiguous()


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

    def _weighted_trace_t_core(self, cache, Wb, out_dim=None):
        Nx = cache['Nx']
        nu = cache['nu']
        q = cache['q']
        G = cache['G']
        u = cache['Sxb']
        Omega = cache['Omega']
        W = self._coerce_weighted_trace_matrix(cache, Wb, out_dim=out_dim)
        den = (nu.view(1, -1) + q).clamp_min(torch.finfo(G.dtype).tiny)
        lam = (nu.view(1, -1) + Nx) / den
        R = lam * (lam + 2.0 / den)
        a = torch.einsum('bmn,bsm,bsn->bs', W, u, u)
        btr = torch.einsum('bmn,smn->bs', W, Omega)
        C = R * a - lam * btr
        return W, den, lam, R, a, btr, C

    def hessian_directional_derivative_from_cache(self, cache, Q, out_dim=None):
        """
        Input-gradient of ``<Q_b, ∂²f/∂x²>`` for each batch row.
        """
        with torch.no_grad():
            alpha = cache['alpha']
            G = cache['G']
            u = cache['Sxb']
            Omega = cache['Omega']
            W, den, lam, R, a, btr, C = self._weighted_trace_t_core(cache, Q, out_dim=out_dim)
            M = W + W.transpose(-1, -2)
            Mu = torch.einsum('bmn,bsn->bsm', M, u)
            r = torch.einsum('sij,bsj->bsi', Omega, Mu)
            F = (2.0 * lam * btr - 4.0 * R * a) / den
            grad_C = R.unsqueeze(-1) * r + F.unsqueeze(-1) * u
            out = torch.einsum('bs,bsi->bi', alpha.unsqueeze(0) * G, grad_C - lam.unsqueeze(-1) * C.unsqueeze(-1) * u)
            out = out.to(self.dtype).contiguous()
            return out if out_dim is not None else out.unsqueeze(1)

    def weighted_trace_hessians_from_cache(self, cache, Wb, out_dim=None):
        """Contract the input Hessian with ``Wb``; ``Wb=None`` gives the Laplacian."""
        with torch.no_grad():
            _, _, _, _, _, _, C = self._weighted_trace_t_core(cache, Wb, out_dim=out_dim)
            out = torch.einsum('s,bs,bs->b', cache['alpha'], cache['G'], C).to(self.dtype).contiguous()
            return out if out_dim is not None else out.unsqueeze(1)

    def weighted_trace_hessians_hessian_from_cache(self, cache, Wb, out_dim=None):
        """Return ``∇²_x <Wb, ∂²f/∂x²>`` for the cached Student-t mixture."""
        with torch.no_grad():
            alpha = cache['alpha']
            G = cache['G']
            u = cache['Sxb']
            Omega = cache['Omega']
            W, den, lam, R, a, btr, C = self._weighted_trace_t_core(cache, Wb, out_dim=out_dim)
            M = W + W.transpose(-1, -2)
            Mu = torch.einsum('bmn,bsn->bsm', M, u)
            r = torch.einsum('sij,bsj->bsi', Omega, Mu)
            Kmat = torch.einsum('sim,bmn,snj->bsij', Omega, M, Omega)
            F = (2.0 * lam * btr - 4.0 * R * a) / den
            E = F - lam * C
            gradE_r = -(4.0 * R / den) - lam * R
            gradE_u = (24.0 * R * a - 8.0 * lam * btr) / den.square() + 2.0 * lam * C / den - lam * F
            gradE = gradE_r.unsqueeze(-1) * r + gradE_u.unsqueeze(-1) * u
            dR = -(4.0 * R / den).unsqueeze(-1) * u
            Pvec = R.unsqueeze(-1) * r + E.unsqueeze(-1) * u
            core = (
                R.unsqueeze(-1).unsqueeze(-1) * Kmat
                + E.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0)
                + r.unsqueeze(-1) * dR.unsqueeze(-2)
                + u.unsqueeze(-1) * gradE.unsqueeze(-2)
                - lam.unsqueeze(-1).unsqueeze(-1) * Pvec.unsqueeze(-1) * u.unsqueeze(-2)
            )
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

        For ``T_Model`` the trainable ``a`` parameters are softmax logits, so the
        forward model is not linear in them.  This helper exposes the Student-t
        component design matrix ``G_s(x)`` for legacy linear refinement hooks;
        writing the solution back to logits should be interpreted as a warm-start
        surrogate, not an exact varpro step.
        """
        segments = torch.arange(self.num_segments, device=x.device, dtype=torch.long)
        y2 = y.to(dtype=x.dtype, device=x.device)
        if y2.ndim == 1:
            y2 = y2.unsqueeze(-1)
        y2 = y2[:, :1]
        cache = self.build_cache((x, y2), segments)
        G = cache['G'].to(dtype=STS.dtype, device=STS.device)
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
                raise ValueError(f"STS has only {P} columns, but T_Model needs at least {S}")

        D = design.unsqueeze(1)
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
