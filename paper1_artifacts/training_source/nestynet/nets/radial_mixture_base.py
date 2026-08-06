# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
from dataclasses import dataclass, field

import torch

from .base import Segmented_Base_Model
from .builder import register
from .pdf_canonical import PDFCanonicalMixin


class RadialKernel:
    """Radial profile η(t), t = (x-b)^T A A^T (x-b)."""

    name = "radial"

    def value_d1_d2(self, t):
        raise NotImplementedError

    def normalisation_constant(self, dim, dtype, device):
        raise NotImplementedError

    def second_moment_per_coordinate(self, dim, dtype, device):
        raise NotImplementedError


@dataclass(frozen=True)
class GaussianRadialKernel(RadialKernel):
    name: str = "gaussian"

    def value_d1_d2(self, t):
        eta = torch.exp(-0.5 * t)
        eta1 = -0.5 * eta
        eta2 = 0.25 * eta
        return eta, eta1, eta2

    def normalisation_constant(self, dim, dtype, device):
        val = (2.0 * math.pi) ** (-0.5 * dim)
        return torch.as_tensor(val, dtype=dtype, device=device)

    def second_moment_per_coordinate(self, dim, dtype, device):
        return torch.ones((), dtype=dtype, device=device)


@dataclass(frozen=True)
class FlatTopBumpRadialKernel(RadialKernel):
    """C² compact ellipsoidal flat-top profile in squared radius t.

    η(t) = 1 for t <= inner_radius²,
         = smootherstep((outer_radius² - t)/(outer_radius²-inner_radius²)) in the skirt,
         = 0 for t >= outer_radius².
    """

    inner_radius: float = 0.0
    outer_radius: float = 1.0
    quadrature_nodes: int = 4097
    name: str = "flat_top_bump"
    _norm_cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    _moment_cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        if self.inner_radius < 0.0:
            raise ValueError("inner_radius must be non-negative")
        if self.outer_radius <= self.inner_radius:
            raise ValueError("outer_radius must be larger than inner_radius")
        if self.quadrature_nodes < 64:
            raise ValueError("quadrature_nodes must be at least 64")

    @property
    def inner_t(self):
        return float(self.inner_radius) ** 2

    @property
    def outer_t(self):
        return float(self.outer_radius) ** 2

    def value_d1_d2(self, t):
        ta = torch.as_tensor(self.inner_t, dtype=t.dtype, device=t.device)
        tb = torch.as_tensor(self.outer_t, dtype=t.dtype, device=t.device)
        width = tb - ta
        s = ((tb - t) / width).clamp(0.0, 1.0)

        eta_mid = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
        sp = 30.0 * s * s * (1.0 - s) * (1.0 - s)
        spp = 60.0 * s * (2.0 * s * s - 3.0 * s + 1.0)

        eta = torch.where(t <= ta, torch.ones_like(t), torch.where(t >= tb, torch.zeros_like(t), eta_mid))
        eta1 = torch.where((t > ta) & (t < tb), -sp / width, torch.zeros_like(t))
        eta2 = torch.where((t > ta) & (t < tb), spp / (width * width), torch.zeros_like(t))
        return eta, eta1, eta2

    def normalisation_constant(self, dim, dtype, device):
        key = (int(dim), str(dtype), str(device))
        cached = self._norm_cache.get(key)
        if cached is not None:
            return cached

        q = torch.linspace(0.0, float(self.outer_radius), int(self.quadrature_nodes), dtype=dtype, device=device)
        t = q * q
        eta, _, _ = self.value_d1_d2(t)
        power = int(dim) - 1
        integrand = eta * q.pow(power)
        if power > 0:
            integrand = torch.where(q == 0, torch.zeros_like(integrand), integrand)
        radial_int = torch.trapezoid(integrand, q)
        sphere_area = 2.0 * math.pi ** (0.5 * dim) / math.gamma(0.5 * dim)
        denom = sphere_area * radial_int
        C = (1.0 / denom).to(dtype=dtype, device=device)
        self._norm_cache[key] = C
        return C

    def second_moment_per_coordinate(self, dim, dtype, device):
        key = (int(dim), str(dtype), str(device))
        cached = self._moment_cache.get(key)
        if cached is not None:
            return cached

        q = torch.linspace(0.0, float(self.outer_radius), int(self.quadrature_nodes), dtype=dtype, device=device)
        t = q * q
        eta, _, _ = self.value_d1_d2(t)
        denom = torch.trapezoid(eta * q.pow(int(dim) - 1), q)
        numer = torch.trapezoid(eta * q.pow(int(dim) + 1), q)
        moment = (numer / denom / float(dim)).to(dtype=dtype, device=device)
        self._moment_cache[key] = moment
        return moment


class RadialMixtureBase(PDFCanonicalMixin, Segmented_Base_Model):
    """Normalised positive mixture with a pluggable radial profile.

    One component is

        |det A| C_η η((x-b)^T A A^T (x-b)),

    and the full model is a softmax-weighted mixture of these components. The
    triangular factor A is the same precision/Cholesky-style object used by
    P_Model, so full ellipsoidal correlations are retained.
    """

    _flag_overrides = dict(K_Hermitian=True)
    radial_kernel: RadialKernel = GaussianRadialKernel()

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width, a_piece_decay_factor=0.01, radial_kernel=None):
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=seg_width, a_piece_decay_factor=a_piece_decay_factor)
        if Nout_size != 1:
            raise ValueError("RadialMixtureBase currently supports Nout_size == 1 only")
        self.radial_kernel = radial_kernel if radial_kernel is not None else self.__class__.radial_kernel
        self._anchor_segment = 0

    # ------------------------------------------------------------------
    # Shared construction helpers
    # ------------------------------------------------------------------

    def _all_mixture_weights(self):
        a_list, _, _, _ = self.get_parameters()
        a_logits_all = torch.stack([ap.view(-1) for ap in a_list], dim=-1)
        if a_logits_all.size(0) != 1:
            raise ValueError("RadialMixtureBase currently supports one output only")
        return torch.softmax(a_logits_all, dim=-1)[0]

    def component_masses(self, segments=None):
        """Return structurally normalized mixture masses for the selected components."""
        alpha = self._all_mixture_weights()
        if segments is None:
            return alpha
        seg_t = torch.as_tensor(segments, device=alpha.device, dtype=torch.long)
        return alpha.index_select(0, seg_t)

    def integrated_mass(self, segments=None):
        """Return the exact analytic integral of the selected normalized components."""
        return self.component_masses(segments).sum()

    def _canonical_pdf_component_from_moments(self, mu, cov, **kwargs):
        dev, dt = mu.device, mu.dtype
        eye = torch.eye(self.Nx_size, dtype=dt, device=dev)
        cov = 0.5 * (cov + cov.T)
        precision = torch.linalg.inv(cov)
        kappa = self.radial_kernel.second_moment_per_coordinate(self.Nx_size, dt, dev)
        Omega = kappa * precision

        bump_quantile = kwargs.get("bump_quantile", None)
        if bump_quantile is not None and hasattr(self.radial_kernel, "outer_t"):
            X = kwargs.get("X", None)
            moment_weight = kwargs.get("moment_weight", None)
            if X is not None and moment_weight is not None:
                xc = X - mu.reshape(1, -1)
                q = torch.einsum("bi,ij,bj->b", xc, Omega, xc)
                q_quant = self._canonical_pdf_weighted_quantile(q, moment_weight, float(bump_quantile))
                if torch.isfinite(q_quant) and float(q_quant.item()) > torch.finfo(dt).eps:
                    scale = math.sqrt(float(self.radial_kernel.outer_t) / float(q_quant.item()))
                    Omega = (scale * scale) * Omega

        Omega = 0.5 * (Omega + Omega.T) + torch.finfo(dt).eps * eye
        A = torch.linalg.cholesky(Omega)
        return {"mu": mu, "A": A}

    def _canonical_pdf_evaluate_components(self, x, segments):
        seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        return self._evaluate_components(x, seg_t)["G"]

    def _canonical_pdf_set_segment(self, seg_idx, component, *, refresh=True, update_seed=False):
        tri = torch.tril_indices(self.Nx_size, self.Nx_size, 0, device=component["A"].device)
        self.set_segment_parameters(
            int(seg_idx),
            b=component["mu"],
            K=component["A"][tri[0], tri[1]].reshape(1, -1),
            refresh=refresh,
            update_seed=update_seed,
        )

    def _parse_data(self, data):
        if not isinstance(data, (tuple, list)):
            raise TypeError("data must be a tuple/list")
        if len(data) == 2:
            x, y = data
            y_sigma = None
        elif len(data) >= 3:
            x, y, y_sigma = data[0], data[1], data[2]
        else:
            raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        return x, y, y_sigma

    def _gather_params(self, segments, device, dtype):
        Nx = self.Nx_size
        Lt = (Nx * (Nx + 1)) // 2
        seg_t = torch.as_tensor(segments, device=device, dtype=torch.long)
        S = int(seg_t.numel())
        tri = torch.tril_indices(Nx, Nx, offset=0, device=device)

        _, b_list, _, K_list = self.get_parameters()
        alpha_all = self._all_mixture_weights()
        alpha = alpha_all.index_select(0, seg_t).to(device=device, dtype=dtype).contiguous()

        b_all = torch.stack([bp.view(-1) for bp in b_list], dim=0)
        b = b_all.index_select(0, seg_t).view(S, Nx).to(device=device, dtype=dtype).contiguous()

        K_all = torch.stack([kp.view(-1) for kp in K_list], dim=0)
        K_sel = K_all.index_select(0, seg_t)[:, :Lt].to(device=device, dtype=dtype)
        A = torch.zeros(S, Nx, Nx, dtype=dtype, device=device)
        A[:, tri[0], tri[1]] = K_sel
        Omega = torch.einsum('sik,skj->sij', A, A.transpose(-1, -2))

        diagA = A.diagonal(dim1=-2, dim2=-1)
        normal = self.radial_kernel.normalisation_constant(Nx, dtype, device) * diagA.abs().prod(dim=-1)

        eye = torch.eye(Nx, dtype=dtype, device=device).expand(S, Nx, Nx)
        A_inv = torch.linalg.solve_triangular(A, eye, upper=False)
        A_inv_T = A_inv.transpose(-1, -2).contiguous()

        return dict(seg_t=seg_t, S=S, Lt=Lt, tri=tri, alpha=alpha, b=b, A=A.contiguous(), A_inv_T=A_inv_T, Omega=Omega.contiguous(), normal=normal.contiguous())

    def _evaluate_components(self, x, segments):
        device, dtype = x.device, x.dtype
        B, Nx = x.shape
        pieces = self._gather_params(segments, device, dtype)
        alpha = pieces['alpha']
        b = pieces['b']
        Omega = pieces['Omega']
        normal = pieces['normal']

        xb = x[:, None, :] - b[None, :, :]
        Sxb = torch.einsum('sij,bsj->bsi', Omega, xb)
        quad = (xb * Sxb).sum(dim=-1)
        eta, eta1, eta2 = self.radial_kernel.value_d1_d2(quad)
        G = normal[None, :] * eta
        f = torch.einsum('s,bs->b', alpha, G).unsqueeze(-1).contiguous()

        cache = {
            'SegmentedModel': True,
            'kernel_name': getattr(self.radial_kernel, 'name', self.radial_kernel.__class__.__name__),
            'Nx': Nx,
            'S': pieces['S'],
            'Pseg': 1 + Nx + pieces['Lt'],
            'O': 1,
            'Lt': pieces['Lt'],
            'tri': pieces['tri'],
            'x': x.contiguous(),
            'alpha': alpha,
            'b': b,
            'A': pieces['A'],
            'A_inv_T': pieces['A_inv_T'],
            'Omega': Omega,
            'normal': normal,
            'quad': quad.contiguous(),
            'eta': eta.contiguous(),
            'eta1': eta1.contiguous(),
            'eta2': eta2.contiguous(),
            'G': G.contiguous(),
            'f': f,
            'xb': xb.contiguous(),
            'Sxb': Sxb.contiguous(),
        }
        return cache

    def build_cache(self, data, segments):
        x, y, y_sigma = self._parse_data(data)
        cache = self._evaluate_components(x, segments)
        cache['y'] = y.contiguous()
        B = x.shape[0]
        O = 1
        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=x.device, dtype=x.dtype)
            if sig.ndim == 0:
                sig = sig.expand(B, O)
            elif sig.ndim == 1:
                sig = sig.unsqueeze(-1).expand(B, O)
            elif sig.ndim >= 3:
                sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))
            eps = torch.finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache['target_sigma'] = sig.contiguous()
            cache['sample_weights'] = (1.0 / (sig * sig)).contiguous()
        return cache

    def forward(self, x):
        segments = torch.arange(self.num_segments, device=x.device, dtype=torch.long)
        return self._evaluate_components(x, segments)['f']

    # ------------------------------------------------------------------
    # Input derivatives
    # ------------------------------------------------------------------

    def grad(self, x):
        with torch.no_grad():
            cache = self._evaluate_components(x, torch.arange(self.num_segments, device=x.device, dtype=torch.long))
            alpha = cache['alpha']
            normal = cache['normal']
            eta1 = cache['eta1']
            Sxb = cache['Sxb']
            coeff = alpha.view(1, -1) * normal.view(1, -1) * (2.0 * eta1)
            g = torch.einsum('bs,bsi->bi', coeff, Sxb)
            return g.unsqueeze(1).contiguous()

    def grad_grad(self, x):
        with torch.no_grad():
            cache = self._evaluate_components(x, torch.arange(self.num_segments, device=x.device, dtype=torch.long))
            alpha = cache['alpha']
            normal = cache['normal']
            eta1 = cache['eta1']
            eta2 = cache['eta2']
            Sxb = cache['Sxb']
            Omega = cache['Omega']
            c1 = alpha.view(1, -1) * normal.view(1, -1) * (2.0 * eta1)
            c2 = alpha.view(1, -1) * normal.view(1, -1) * (4.0 * eta2)
            H_iso = torch.einsum('bs,sij->bij', c1, Omega)
            H_rank = torch.einsum('bs,bsi,bsj->bij', c2, Sxb, Sxb)
            H = H_iso + H_rank
            H = 0.5 * (H + H.transpose(-1, -2))
            return H.unsqueeze(1).contiguous()

    # ------------------------------------------------------------------
    # Parameter Jacobian for f
    # ------------------------------------------------------------------

    def _f_param_blocks_from_cache(self, cache):
        S, tri = cache['S'], cache['tri']
        alpha = cache['alpha']
        G = cache['G']
        f = cache['f']
        xb = cache['xb']
        Sxb = cache['Sxb']
        A = cache['A']
        A_invT = cache['A_inv_T']
        normal = cache['normal']
        eta = cache['eta']
        eta1 = cache['eta1']

        d_a = alpha.view(1, S) * (G - f)
        d_b = alpha.view(1, S, 1) * (-2.0 * normal.view(1, S, 1) * eta1.unsqueeze(-1) * Sxb)
        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)
        T = normal.view(1, S, 1, 1) * (eta.unsqueeze(-1).unsqueeze(-1) * A_invT.unsqueeze(0) + 2.0 * eta1.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsij,sjk->bsik', outer, A))
        d_K = alpha.view(1, S, 1, 1) * T
        d_K = d_K[:, :, tri[0], tri[1]]
        return d_a, d_b, d_K

    def _flatten_blocks(self, d_a, d_b, d_K):
        B = d_a.size(0)
        block = torch.cat([d_a.unsqueeze(-1), d_b, d_K], dim=2)
        return block.reshape(B, -1)

    def analytic_jacobian(self, x, segments=None):
        with torch.no_grad():
            if segments is None:
                segments = torch.arange(self.num_segments, device=x.device, dtype=torch.long)
            cache = self._evaluate_components(x, segments)
            d_a, d_b, d_K = self._f_param_blocks_from_cache(cache)
            B = x.shape[0]
            dG_da = d_a.unsqueeze(1).unsqueeze(1)
            dG_db = d_b.permute(0, 2, 1).unsqueeze(1)
            dG_dK = d_K.permute(0, 2, 1).unsqueeze(1)
            dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)
            return dG_block.permute(0, 1, 3, 2).contiguous().view(B, 1, -1)

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        d_a, d_b, d_K = self._f_param_blocks_from_cache(cache)
        B = d_a.size(0)
        dG_da = d_a.unsqueeze(1).unsqueeze(1)
        dG_db = d_b.permute(0, 2, 1).unsqueeze(1)
        dG_dK = d_K.permute(0, 2, 1).unsqueeze(1)
        dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)
        J = dG_block.permute(0, 1, 3, 2).contiguous().view(B, 1, -1)
        if out_dim is not None:
            return J[:, 0]
        return J

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
        Pseg = 1 + Nx + Lt
        v_flat = v.to(cache['G']).reshape(-1)
        if v_flat.numel() != S * Pseg:
            raise ValueError("incompatible v length")
        v_seg = v_flat.view(S, Pseg)
        v_a = v_seg[:, 0]
        v_b = v_seg[:, 1:1+Nx]
        v_K = v_seg[:, 1+Nx:]
        d_a, d_b, d_K = self._f_param_blocks_from_cache(cache)
        jvp = torch.matmul(d_a, v_a) + torch.einsum('bsd,sd->b', d_b, v_b) + torch.einsum('bsd,sd->b', d_K, v_K)
        return jvp.unsqueeze(1)

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        d_a, d_b, d_K = self._f_param_blocks_from_cache(cache)
        B = d_a.size(0)
        v = v.reshape(B, 1).to(d_a)
        v_da = (v * d_a).sum(dim=0)
        v_db = (v.unsqueeze(-1) * d_b).sum(dim=0)
        v_dK = (v.unsqueeze(-1) * d_K).sum(dim=0)
        parts = [torch.cat([v_da[k:k+1], v_db[k], v_dK[k]]) for k in range(cache['S'])]
        return torch.cat(parts).unsqueeze(0).contiguous()

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        d_a, d_b, d_K = self._f_param_blocks_from_cache(cache)
        Gmat = self._flatten_blocks(d_a, d_b, d_K)
        sample_weights = cache.get('sample_weights')
        if sample_weights is None:
            H = torch.einsum('bi,bj->ij', Gmat, Gmat)
        else:
            w = sample_weights.flatten().to(Gmat)
            H = torch.einsum('b,bi,bj->ij', w, Gmat, Gmat)
        return H.unsqueeze(0).to(self.dtype).contiguous()

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        d_a, d_b, d_K = self._f_param_blocks_from_cache(cache)
        Gmat = self._flatten_blocks(d_a, d_b, d_K)
        sample_weights = cache.get('sample_weights')
        if sample_weights is None:
            d = (Gmat * Gmat).sum(dim=0)
        else:
            w = sample_weights.flatten().to(Gmat)
            d = (w[:, None] * Gmat * Gmat).sum(dim=0)
        return d.unsqueeze(0).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # Parameter Jacobian for ∇_x f
    # ------------------------------------------------------------------

    def _grad_param_blocks_from_cache(self, cache):
        Nx, S, tri = cache['Nx'], cache['S'], cache['tri']
        alpha = cache['alpha']
        G = cache['G']
        xb = cache['xb']
        Sxb = cache['Sxb']
        A = cache['A']
        A_invT = cache['A_inv_T']
        Omega = cache['Omega']
        normal = cache['normal']
        eta1 = cache['eta1']
        eta2 = cache['eta2']
        B = G.size(0)

        D = 2.0 * normal.view(1, S) * eta1
        E = 4.0 * normal.view(1, S) * eta2
        comp_grad = D.unsqueeze(-1) * Sxb
        grad_f = torch.einsum('s,bsi->bi', alpha, comp_grad)

        J_a = alpha.view(1, S, 1) * (comp_grad - grad_f[:, None, :])
        J_b = alpha.view(1, S, 1, 1) * (-(E.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bsi,bsj->bsij', Sxb, Sxb)) - D.unsqueeze(-1).unsqueeze(-1) * Omega.unsqueeze(0))

        q = torch.einsum('sji,bsj->bsi', A, xb)
        term_D = D.unsqueeze(-1).unsqueeze(-1) * A_invT.unsqueeze(0) + E.unsqueeze(-1).unsqueeze(-1) * xb.unsqueeze(-1) * q.unsqueeze(-2)
        term1 = term_D.unsqueeze(2) * Sxb.unsqueeze(-1).unsqueeze(-1)
        eye = torch.eye(Nx, dtype=G.dtype, device=G.device).view(1, 1, Nx, Nx, 1)
        term2 = D.view(B, S, 1, 1, 1) * (eye * q.unsqueeze(2).unsqueeze(3) + A.unsqueeze(0).unsqueeze(3) * xb.unsqueeze(2).unsqueeze(4))
        J_K_full = alpha.view(1, S, 1, 1, 1) * (term1 + term2)
        J_K = J_K_full[:, :, :, tri[0], tri[1]]
        return J_a, J_b, J_K

    def grad_analytic_jacobian(self, x, segments):
        with torch.no_grad():
            cache = self._evaluate_components(x, segments)
            J_a, J_b, J_K = self._grad_param_blocks_from_cache(cache)
            B, Nx = x.shape
            dGrad_da = J_a.permute(0, 2, 1).unsqueeze(1).unsqueeze(3)
            dGrad_db = J_b.permute(0, 2, 3, 1).unsqueeze(1)
            dGrad_dK = J_K.permute(0, 2, 3, 1).unsqueeze(1)
            dGrad_block = torch.cat([dGrad_da, dGrad_db, dGrad_dK], dim=3)
            return dGrad_block.permute(0, 1, 2, 4, 3).contiguous().view(B, 1, Nx, -1)

    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        Nx, S, Lt = cache['Nx'], cache['S'], cache['Lt']
        Pseg = 1 + Nx + Lt
        v_flat = v.to(cache['G']).reshape(-1)
        if v_flat.numel() != S * Pseg:
            raise ValueError("incompatible v length")
        v_seg = v_flat.view(S, Pseg)
        v_a = v_seg[:, 0]
        v_b = v_seg[:, 1:1+Nx]
        v_K = v_seg[:, 1+Nx:]
        J_a, J_b, J_K = self._grad_param_blocks_from_cache(cache)
        Jv = torch.einsum('bsi,s->bi', J_a, v_a) + torch.einsum('bsij,sj->bi', J_b, v_b) + torch.einsum('bsil,sl->bi', J_K, v_K)
        return Jv if out_dim is not None else Jv.unsqueeze(1)

    def grad_analytic_vjp_from_cache(self, cache, v, out_dim=None):
        J_a, J_b, J_K = self._grad_param_blocks_from_cache(cache)
        B, S, Nx = J_a.shape
        v_flat = v.reshape(B, Nx).to(J_a)
        g_a = torch.einsum('bi,bsi->s', v_flat, J_a)
        g_b = torch.einsum('bi,bsij->sj', v_flat, J_b)
        g_K = torch.einsum('bi,bsil->sl', v_flat, J_K)
        parts = [torch.cat([g_a[k:k+1], g_b[k], g_K[k]]) for k in range(S)]
        return torch.cat(parts).unsqueeze(0).to(self.dtype).contiguous()

    def grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        J_a, J_b, J_K = self._grad_param_blocks_from_cache(cache)
        B, S, Nx = J_a.shape
        Gmat = torch.cat([J_a.unsqueeze(-1), J_b, J_K], dim=-1).permute(0, 2, 1, 3).reshape(B * Nx, -1)
        sample_weights = cache.get('sample_weights')
        if sample_weights is None:
            H = Gmat.T @ Gmat
        else:
            w = sample_weights.to(Gmat)
            if w.ndim == 2 and w.size(1) == 1:
                w = w[:, 0].repeat_interleave(Nx)
            else:
                w = w.reshape(B, -1).mean(dim=1).repeat_interleave(Nx)
            H = torch.einsum('b,bi,bj->ij', w, Gmat, Gmat)
        return H.unsqueeze(0).to(self.dtype).contiguous()

    def grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        J_a, J_b, J_K = self._grad_param_blocks_from_cache(cache)
        B, S, Nx = J_a.shape
        Gmat = torch.cat([J_a.unsqueeze(-1), J_b, J_K], dim=-1).permute(0, 2, 1, 3).reshape(B * Nx, -1)
        sample_weights = cache.get('sample_weights')
        if sample_weights is None:
            d = (Gmat * Gmat).sum(dim=0)
        else:
            w = sample_weights.to(Gmat)
            if w.ndim == 2 and w.size(1) == 1:
                w = w[:, 0].repeat_interleave(Nx)
            else:
                w = w.reshape(B, -1).mean(dim=1).repeat_interleave(Nx)
            d = (w[:, None] * Gmat * Gmat).sum(dim=0)
        return d.unsqueeze(0).to(self.dtype).contiguous()


@register
class RadialGaussianP_Model(RadialMixtureBase):
    radial_kernel = GaussianRadialKernel()


@register
class EllipsoidalBump_Model(RadialMixtureBase):
    radial_kernel = FlatTopBumpRadialKernel(inner_radius=0.0, outer_radius=1.0)

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width, a_piece_decay_factor=0.01, inner_radius=0.0, outer_radius=1.0, quadrature_nodes=4097):
        kernel = FlatTopBumpRadialKernel(inner_radius=inner_radius, outer_radius=outer_radius, quadrature_nodes=quadrature_nodes)
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=seg_width, a_piece_decay_factor=a_piece_decay_factor, radial_kernel=kernel)
